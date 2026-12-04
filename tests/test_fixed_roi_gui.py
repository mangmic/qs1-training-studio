"""Exercise the real Qt recipe page and ROI widgets with an isolated catalog."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QListWidget, QPushButton

from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_roi_recipes import FixedRecipeEditor, RecipeBatchPreview
from qs1_studio.ui_views import PixelRegions
from qs1_studio.view_recipes import get_view_recipe


def click(widget, title):
    button = next(button for button in widget.findChildren(QPushButton) if button.text() == title)
    QTest.mouseClick(button, Qt.LeftButton)


class FixedRoiGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_register_draw_edit_save_and_preview_in_studio(self):
        with tempfile.TemporaryDirectory(prefix="QS1 GUI ROI ") as folder:
            root = Path(folder)
            source = root / "기준.bmp"
            frame = np.full((140, 200, 3), 42, dtype=np.uint8)
            for x in (42, 129):
                cv2.rectangle(frame, (x, 38), (x+40, 97), (135, 125, 107), -1)
                cv2.rectangle(frame, (x+7, 47), (x+33, 74), (80, 73, 60), -1)
                for y in range(48, 91, 8):
                    cv2.line(frame, (x-6, y), (x, y), (165, 172, 173), 3)
                    cv2.line(frame, (x+40, y), (x+46, y), (165, 172, 173), 3)
            source.write_bytes(cv2.imencode(".bmp", frame)[1].tobytes())
            with patch.object(StudioWindow, "poll_gpu"):
                window = StudioWindow(root / "스튜디오")
            window.setStyleSheet(STYLE)
            window.setFont(QFont("Malgun Gothic", 10))
            self.addCleanup(window.deleteLater)
            self.addCleanup(window.close)
            window.show()
            QTest.qWait(100)
            names = [window.nav.item(i).text() for i in range(window.nav.count())]
            window.nav.setCurrentRow(names.index("이미지 관리"))
            page = window.stack.currentWidget()
            self.assertFalse({"검사 영역 설정", "ROI 일괄 적용"} &
                             {button.text() for button in page.findChildren(QPushButton)})
            window.nav.setCurrentRow(names.index("ROI 레시피 관리"))
            self.assertEqual(window.nav.currentItem().text(), "ROI 레시피 관리")
            window.catalog.set_classes(["스크래치", "후크불량"])
            self.assertTrue(window.catalog.import_image(source, "good", "QS1", position="CAP-FRONT"))
            second = root / "기준 두번째.bmp"
            frame[5:10, 5:10] = 241
            second.write_bytes(cv2.imencode(".bmp", frame)[1].tobytes())
            self.assertTrue(window.catalog.import_image(second, "good", "QS1", position="CAP-FRONT"))
            failures = []

            def edit():
                try:
                    dialog = self.app.activeModalWidget()
                    self.assertIsInstance(dialog, FixedRecipeEditor)
                    dialog.capture.selectAll()
                    QTest.keyClicks(dialog.capture, "CAP-FRONT")
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
                        click(dialog, "기준 이미지 등록")
                    self.assertIn("200 × 140", dialog.reference.text())
                    self.assertEqual(dialog.direction.count(), 4)
                    dialog.slot.setCurrentIndex(1)

                    def set_classes():
                        try:
                            classes_dialog = self.app.activeModalWidget()
                            items = classes_dialog.findChild(QListWidget)
                            self.assertEqual(items.item(1).text(), "후크불량")
                            self.assertEqual(items.item(1).checkState(), Qt.Unchecked)
                            items.setCurrentRow(1)
                            items.setFocus()
                            QTest.keyClick(items, Qt.Key_Space)
                            self.assertEqual(items.item(1).checkState(), Qt.Checked)
                            click(classes_dialog, "저장")
                        except Exception as exc:
                            failures.append(exc)
                            self.app.activeModalWidget().reject()

                    QTimer.singleShot(100, set_classes)
                    click(dialog, "방향별 검사 클래스")
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(second), "")):
                        from PySide6.QtWidgets import QInputDialog
                        with patch.object(QInputDialog, "getText", return_value=("CAP-FRONT-2", True)):
                            click(dialog, "촬영 위치 추가")
                        click(dialog, "기준 이미지 등록")
                    self.assertEqual(dialog.position.count(), 2)
                    dialog.position.setCurrentIndex(0)

                    def draw():
                        try:
                            bounds = self.app.activeModalWidget()
                            self.assertIsInstance(bounds, PixelRegions)
                            bounds.view.fit_image()
                            a, b = [bounds.view.mapFromScene(QPointF(x, y)) for x, y in ((25, 30), (110, 105))]
                            viewport = bounds.view.viewport()
                            QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, a)
                            QTest.mouseMove(viewport, b)
                            QTest.mouseRelease(viewport, Qt.LeftButton, Qt.ShiftModifier, b)
                            self.assertTrue(bounds.view.boxes[0])
                            inside = bounds.view.mapFromScene(QPointF(60, 60))
                            moved = bounds.view.mapFromScene(QPointF(70, 68))
                            QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, inside)
                            QTest.mouseMove(viewport, moved)
                            QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, moved)
                            self.assertAlmostEqual(bounds.pixels(bounds.view.boxes[0])[0], 35, delta=1)
                            right, bottom = bounds.pixels(bounds.view.boxes[0])[2:]
                            corner = bounds.view.mapFromScene(QPointF(right, bottom))
                            larger = bounds.view.mapFromScene(QPointF(135, 125))
                            QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, corner)
                            QTest.mouseMove(viewport, larger)
                            QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, larger)
                            self.assertAlmostEqual(bounds.pixels(bounds.view.boxes[0])[2], 135, delta=1)
                            click(bounds, "원본 배율")
                            self.assertEqual(bounds.view.transform().m11(), 1)
                            click(bounds, "화면에 맞춤")
                            for field, value in zip(bounds.values, (24, 30, 110, 105)):
                                field.setValue(value)
                            bounds.values[-1].editingFinished.emit()
                            click(bounds, "저장")
                        except Exception as exc:
                            failures.append(exc)
                            self.app.activeModalWidget().reject()

                    with patch.object(dialog, "region_details",
                                      return_value={"id": "slot2", "name": "제품 외관", "task": "appearance", "roi": None}):
                        QTimer.singleShot(100, draw)
                        click(dialog, "영역 추가")
                    self.assertEqual(dialog.regions.count(), 1)
                    click(dialog, "새 버전 저장")
                except Exception as exc:
                    failures.append(exc)
                finally:
                    if (active := self.app.activeModalWidget()) and active.isVisible():
                        active.reject()

            QTimer.singleShot(100, edit)
            click(window.stack.currentWidget(), "이전 형식 레시피 만들기")
            if failures:
                raise failures[0]
            identifier = window.roi_versions.currentData()
            config = get_view_recipe(window.catalog, identifier)
            self.assertEqual(config["captures"][0]["slot"], 2)
            self.assertEqual(config["captures"][0]["regions"][0]["roi"], [24, 30, 110, 105])
            self.assertTrue(config["views"][0]["class_enabled"][window.catalog.class_records()[1]["id"]])
            self.assertNotEqual(config["views"][0]["reference"], config["views"][0]["positions"][0]["reference"])
            window.train_roi_recipe.setCurrentIndex(window.train_roi_recipe.findData(identifier))
            window.train_roi_view.setCurrentIndex(window.train_roi_view.findData("정면"))
            window.train_roi_region.setCurrentIndex(1)
            self.assertEqual(window.roi_dataset_options()["selected_region"], ("정면", "CAP-FRONT", 2, "slot2"))

            def preview():
                try:
                    dialog = self.app.activeModalWidget()
                    self.assertIsInstance(dialog, RecipeBatchPreview)
                    self.assertEqual(dialog.rows.count(), 2)

                    def inspect():
                        try:
                            bounds = self.app.activeModalWidget()
                            self.assertIsInstance(bounds, PixelRegions)
                            self.assertTrue(bounds.view.readonly)
                            self.assertEqual(bounds.pixels(bounds.view.boxes[0]), [24, 30, 110, 105])
                            if output := os.environ.get("QS1_ROI_GUI_SCREENSHOT"):
                                self.assertTrue(bounds.grab().save(output))
                        except Exception as exc:
                            failures.append(exc)
                        finally:
                            self.app.activeModalWidget().reject()

                    for row in range(dialog.rows.count()):
                        dialog.rows.setCurrentRow(row)
                        QTimer.singleShot(100, inspect)
                        click(dialog, "선택 이미지의 영역 보기")
                except Exception as exc:
                    failures.append(exc)
                finally:
                    self.app.activeModalWidget().reject()

            QTimer.singleShot(100, preview)
            click(window.stack.currentWidget(), "일괄 미리보기")
            if failures:
                raise failures[0]
            print(f"Qt GUI platform: {self.app.platformName()}")
            window.close()
