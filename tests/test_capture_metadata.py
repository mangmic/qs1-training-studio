"""Regression coverage for separated view, capture ID and slot metadata."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QInputDialog, QLineEdit, QPushButton, QToolButton

from qs1_studio.capture_metadata import VIEWS
from qs1_studio.core import StudioError, digest
from qs1_studio.datasets import appearance_plan, build_dataset, verify_dataset
from qs1_studio.fixed_roi import match_regions, new_recipe, register_reference
from qs1_studio.store import Catalog
from qs1_studio.view_recipes import get_view_recipe, save_view_recipe
from tests.test_fixed_roi import picture
from tests.test_gallery_selection import click_image, close_gallery, open_gallery


class CaptureMetadataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="QS1 촬영 분리 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = Catalog(self.root / "자료")
        self.catalog.set_classes(["스크래치"])
        config = new_recipe("QS1")
        reference, size = register_reference(self.catalog, picture(1140))
        for view in config["views"]:
            view.update(reference=reference, size=size)
        front = config["views"][0]
        front["capture"] = "left_front"
        bottom = config["views"][-1]
        bottom.update(capture="left_bottom", positions=[{"position_id": "alternate", "capture": "right_bottom",
                                                         "reference": reference, "size": size}])
        for direction, point, slot, region in (("정면", None, 2, [10, 10, 185, 125]),
                                               ("하면", None, 2, [20, 10, 140, 130]),
                                               ("하면", "alternate", 1, [40, 15, 195, 125])):
            config["captures"].append({"view": direction, "position": point, "slot": slot,
                                       "regions": [{"id": "appearance", "task": "appearance", "name": "외관", "roi": region}]})
        self.recipe = save_view_recipe(self.catalog, {**config, "approved": True})
        self.config = get_view_recipe(self.catalog, self.recipe)

    def image(self, index, **metadata):
        path = self.root / f"한글 시편 {index:02}.bmp"
        path.write_bytes(picture(1141 + index))
        self.assertTrue(self.catalog.import_image(path, "bad", "QS1", **metadata))
        return self.catalog.images()[-1]["id"]

    def test_legacy_migration_backs_up_and_uses_only_verified_slot_mappings(self):
        legacy = {
            "left_front": ("정면", "left_front", 2), "left_bottom": ("하면", "left_bottom", 2),
            "right_bottom": ("하면", "right_bottom", 1), "left_back": ("", "left_back", None),
            "하면 / 슬롯 1": ("하면", "", 1), "상면": ("상면", "", None),
            "left_front / 슬롯 1": ("", "left_front", 1), "확인 전 ID": ("", "확인 전 ID", None),
        }
        ids = {old: self.image(index, product_id=f"제품 {index}", capture_group=f"그룹 {index}")
               for index, old in enumerate(legacy)}
        self.catalog.set_labels({image_id: "0 .4 .4 .1 .1\n" for image_id in ids.values()})
        before = self.catalog.images()
        classes = self.catalog.class_records()
        with self.catalog.db() as db:
            db.execute("DELETE FROM settings WHERE key='capture_metadata_v1'")
            db.execute("ALTER TABLE images DROP COLUMN capture_id")
            db.execute("ALTER TABLE images DROP COLUMN gripper_slot")
            db.executemany("UPDATE images SET position=? WHERE id=?", ids.items())

        reopened = Catalog(self.catalog.root)
        backup, = (reopened.root / "백업").glob("studio-*.sqlite3")
        with closing(sqlite3.connect(backup)) as db:
            self.assertNotIn("capture_id", {entry[1] for entry in db.execute("PRAGMA table_info(images)")})
            self.assertEqual(dict(db.execute("SELECT position,id FROM images")), ids)
        rows = {row["id"]: row for row in reopened.images()}
        for old, expected in legacy.items():
            row = rows[ids[old]]
            self.assertEqual((row["position"], row["capture_id"], row["gripper_slot"]), expected, old)
            self.assertEqual(digest(reopened.original(row)), row["sha"])
        independent = set(before[0]) - {"position", "capture_id", "gripper_slot"}
        for original in before:
            self.assertEqual({key: rows[original["id"]][key] for key in independent},
                             {key: original[key] for key in independent})
        kept = rows[ids["left_front / 슬롯 1"]]
        with self.assertRaisesRegex(StudioError, "레시피 슬롯"):
            match_regions(self.config, kept)
        self.assertEqual(reopened.class_records(), classes)
        self.assertEqual(get_view_recipe(reopened, self.recipe), self.config)
        with reopened.db() as db:
            note = db.execute("SELECT previous FROM metadata_history WHERE image=? AND field='position' AND source='capture-migration'",
                              (ids["left_front / 슬롯 1"],)).fetchone()
            self.assertEqual(note["previous"], "left_front / 슬롯 1")
        self.assertEqual(Catalog(reopened.root).images(), list(rows.values()))
        self.assertEqual(list((reopened.root / "백업").glob("studio-*.sqlite3")), [backup])

    def test_full_and_roi_partial_datasets_report_ambiguous_captures_and_preserve_the_snapshot(self):
        ids = {self.image(index, position="정면", capture_id="left_front" if index % 2 else "") for index in range(8)}
        unclear = self.image(20, position="하면")
        wrong_direction = self.image(21, position="상면", capture_id="left_front", gripper_slot=2)
        self.catalog.set_labels({image_id: "0 .45 .45 .10 .10\n" for image_id in ids | {unclear, wrong_direction}})
        ratios = (50, 50, 0)
        full = build_dataset(self.catalog, ratios, scope="manual", image_ids=ids | {unclear})
        manifest = verify_dataset(full)
        self.assertEqual({(sample["position"], sample["capture_id"], sample["gripper_slot"])
                          for sample in manifest["samples"] if sample["image_id"] == unclear}, {("하면", "", None)})
        frozen = {path: digest(path) for path in full.rglob("*") if path.is_file()}

        scope = {"scope": "manual", "image_ids": ids | {unclear, wrong_direction}, "recipe_id": self.recipe}
        report = appearance_plan(self.catalog, ratios, **scope)[0]
        errors = {item["id"]: item for item in report["excluded"]}
        self.assertIn("촬영 ID 미지정", errors[unclear]["reason"])
        self.assertEqual(errors[unclear]["kind"], "roi")
        self.assertIn("레시피 방향이 다릅니다", errors[wrong_direction]["reason"])
        cropped = build_dataset(self.catalog, ratios, **scope)
        manifest = verify_dataset(cropped)
        self.assertEqual({sample["image_id"] for sample in manifest["samples"]}, ids)
        self.assertEqual({(sample["view_binding"]["view"], sample["view_binding"]["capture"],
                           sample["view_binding"]["slot"], tuple(sample["view_binding"]["product_roi"]))
                          for sample in manifest["samples"]}, {("정면", "left_front", 2, (10, 10, 185, 125))})
        self.assertEqual({path: digest(path) for path in frozen}, frozen)
        self.assertEqual(self.catalog.images_by_id([unclear])[0]["capture_id"], "")

    def test_windows_metadata_dropdown_and_advanced_recipe_mapping(self):
        self.app = app = QApplication.instance() or QApplication([])
        image = self.image(0)
        window = open_gallery(self.catalog)
        self.addCleanup(close_gallery, window)
        click_image(window, image)
        errors = []
        window.show_error = errors.append

        def edit(map_recipe):
            def edit_fields():
                dialog = app.activeModalWidget()
                try:
                    position = dialog.findChild(QComboBox, "position")
                    self.assertEqual(tuple(position.itemText(index) for index in range(position.count())), (*VIEWS, "미지정"))
                    self.assertFalse(position.isEditable())
                    advanced = dialog.findChild(QLineEdit, "capture_id")
                    self.assertFalse(advanced.isVisible())
                    if map_recipe:
                        toggle = next(item for item in dialog.findChildren(QToolButton) if item.text() == "고급 이미지 정보")
                        QTest.mouseClick(toggle, Qt.LeftButton)
                        self.assertTrue(advanced.isVisible())
                        button = next(item for item in dialog.findChildren(QPushButton) if item.text() == "ROI 레시피에서 매핑")

                        def choose(*args):
                            return next(label for label in args[3] if "right_bottom" in label), True

                        with patch.object(QInputDialog, "getItem", side_effect=choose):
                            QTest.mouseClick(button, Qt.LeftButton)
                        self.assertEqual(advanced.text(), "right_bottom")
                        self.assertEqual(dialog.findChild(QComboBox, "gripper_slot").currentData(), 1)
                        dialog.findChild(QLineEdit, "product_id").setText("실물 A")
                        dialog.findChild(QLineEdit, "capture_group").setText("촬영 묶음")
                    else:
                        position.setCurrentIndex(position.findData("상면"))
                    save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Save)
                    QTest.mouseClick(save, Qt.LeftButton)
                except Exception as exc:
                    errors.append(exc)
                    dialog.reject()

            QTimer.singleShot(85, edit_fields)
            QTest.mouseClick(window.gallery_controls["edit"], Qt.LeftButton)
            self.assertFalse(errors)
            self.assertEqual(window.statusBar().currentMessage(), "이미지 정보를 저장했습니다.")

        edit(False)
        row, = self.catalog.images()
        self.assertEqual((row["position"], row["capture_id"], row["gripper_slot"]), ("상면", "", None))
        edit(True)
        row, = Catalog(self.catalog.root).images()
        self.assertEqual(tuple(row[key] for key in ("position", "capture_id", "gripper_slot", "product_id", "capture_group")),
                         ("하면", "right_bottom", 1, "실물 A", "촬영 묶음"))
        self.assertEqual(window.selection_fields["검사 방향"].text(), "하면")
        self.assertIsNone(row["label"])
        print(f"Qt GUI platform: {app.platformName()} · direction and recipe capture verified")
