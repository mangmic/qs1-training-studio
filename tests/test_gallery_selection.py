"""Real Qt input and catalog checks with an isolated, three-page gallery."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPoint, Qt, QThreadPool, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QPushButton

from qs1_studio.annotation_reset import available_restores
from qs1_studio.core import digest, write_json
from qs1_studio.datasets import import_labels
from qs1_studio.store import Catalog
from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_data import THUMBNAIL
from qs1_studio.ui_training_scope import TrainingImages
from tests.test_fixed_roi import picture


def make_gallery(root):
    catalog = Catalog(root / "격리 자료")
    catalog.set_classes(["찍힘"])
    source = root / "한글 원본"
    source.mkdir()
    for number in range(1, 85):
        path = source / f"검사 시편 {number:03d}.bmp"
        path.write_bytes(picture(5010 + number))
        if not catalog.import_image(path, "unknown", "선택 검증", "정면"):
            raise AssertionError(f"시편 등록 실패 {path}")
    return catalog


def open_gallery(catalog):
    with patch.object(StudioWindow, "poll_gpu"):
        window = StudioWindow(catalog.root)
    window.setStyleSheet(STYLE)
    window.nav.setCurrentRow(1)
    window.show()
    QTest.qWait(100)
    return window


def close_gallery(window):
    window.close()
    QThreadPool.globalInstance().waitForDone(5000)
    window.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


def click_image(window, image_id, modifiers=Qt.NoModifier):
    item = window.thumbnail_items[image_id]
    window.gallery.scrollToItem(item)
    QTest.qWait(20)
    center = window.gallery.visualItemRect(item).center()
    if window.gallery.itemAt(center) is not item:
        raise AssertionError(f"시편 {image_id}의 썸네일에 마우스를 위치시키지 못했습니다")
    QTest.mouseClick(window.gallery.viewport(), Qt.LeftButton, modifiers, center)


def click_gallery_menu(button, key):
    menu = button.menu()
    action = next(action for action in menu.actions() if action.objectName() == key)
    if not action.isEnabled():
        raise AssertionError(f"메뉴 항목 비활성 · {key}")
    menu.popup(button.mapToGlobal(QPoint(0, button.height())))
    QTest.qWait(20)
    if not menu.isVisible():
        raise AssertionError(f"메뉴를 열 수 없습니다 · {button.text()}")
    menu.setActiveAction(action)
    QTest.keyClick(menu, Qt.Key_Return)


class GallerySelectionTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        directory = tempfile.TemporaryDirectory(prefix="QS1 갤러리 선택 ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = make_gallery(self.root)
        self.errors, self.reports = [], []

    def show_gallery(self):
        self.window = open_gallery(self.catalog)
        self.window.show_error = self.errors.append
        self.window.show_report = lambda *report: self.reports.append(report)
        self.addCleanup(close_gallery, self.window)

    def press(self, button):
        if isinstance(button, str):
            control = self.window.gallery_controls[button]
            if not isinstance(control, QPushButton):
                click_gallery_menu(self.window.more_button, button)
                return
            button = control
        QTest.mouseClick(button, Qt.LeftButton)

    def wait_for(self, predicate):
        for _ in range(200):
            if predicate():
                return
            QTest.qWait(20)
        self.fail(f"GUI 상태 변경 시간 초과 · {self.errors} · {self.reports}")

    def assert_selection(self, *ids, bulk=False):
        window = self.window
        expected = set(ids)
        on_page = expected.intersection(window.thumbnail_items)
        self.assertEqual(window.selected_ids, expected)
        self.assertEqual({image_id for image_id, item in window.thumbnail_items.items() if item.isSelected()}, on_page)
        counts = f"현재 페이지 선택 {len(on_page)}장 · 전체 선택 {len(expected)}장 · 다른 페이지 선택 {len(expected - on_page)}장"
        self.assertEqual(window.selection_counts.text(), ("일괄 선택 · " if bulk else "") + counts)
        for key in ("label", "good", "bad", "edit", "reset", "delete", "training"):
            self.assertEqual(window.gallery_controls[key].isEnabled(), bool(ids), key)
        if len(expected) == 1 and on_page:
            image_id, = on_page
            self.assertEqual(window.preview_row["id"], image_id)
            self.assertIn(f"이미지 ID {image_id}", window.selection_details.text())
            self.assertTrue(window.selection_fields["외관 품질"].text())
        else:
            self.assertIsNone(window.preview_row)
            self.assertTrue(window.selected_preview.image.isNull())
            self.assertFalse(window.selection_details.text())
            self.assertFalse(any(field.text() for field in window.selection_fields.values()))
        self.assertFalse(self.errors)

    def test_page_boundaries_modifiers_filters_sort_and_explicit_bulk(self):
        self.catalog.patch_images([5], {"category": "good"})
        self.show_gallery()
        window = self.window
        self.assertEqual(tuple(window.thumbnail_items), tuple(range(1, 37)))
        click_image(window, 1)
        self.wait_for(lambda: not window.selected_preview.image.isNull())
        self.assert_selection(1)

        self.press(window.forward)
        self.assert_selection()
        self.assertEqual(tuple(window.thumbnail_items), tuple(range(37, 73)))
        click_image(window, 43)
        self.assert_selection(43)
        self.press(window.back)
        self.assert_selection()

        click_image(window, 3)
        click_image(window, 10, Qt.ShiftModifier)
        self.assert_selection(*range(3, 11))
        click_image(window, 5, Qt.ControlModifier)
        self.assert_selection(3, 4, 6, 7, 8, 9, 10)
        click_image(window, 2, Qt.ControlModifier)
        self.assert_selection(2, 3, 4, 6, 7, 8, 9, 10)
        click_image(window, 6)
        self.assert_selection(6)

        window.category_filter.setCurrentIndex(window.category_filter.findData("good"))
        self.assert_selection()
        self.assertEqual(list(window.thumbnail_items), [5])
        click_image(window, 5)
        window.category_filter.setCurrentIndex(0)
        self.assert_selection()
        click_image(window, 5)
        window.search.setText("080")
        self.assert_selection()
        QTest.keyClick(window.search, Qt.Key_Return)
        self.assertEqual(list(window.thumbnail_items), [80])
        click_image(window, 80)
        window.search.clear()
        QTest.keyClick(window.search, Qt.Key_Return)
        self.assert_selection()
        click_image(window, 11)
        window.gallery_sort.setCurrentIndex(window.gallery_sort.findData("name_desc"))
        self.assert_selection()
        self.assertEqual(tuple(window.thumbnail_items), tuple(range(84, 48, -1)))
        click_image(window, 84)
        window.gallery_page_size.setCurrentIndex(window.gallery_page_size.findData(24))
        self.assert_selection()
        self.assertEqual(tuple(window.thumbnail_items), tuple(range(84, 60, -1)))

        window.gallery_page_size.setCurrentIndex(window.gallery_page_size.findData(36))
        window.gallery_sort.setCurrentIndex(0)
        self.press("select_all")
        self.assert_selection(*range(1, 85), bulk=True)
        self.press(window.forward)
        self.assert_selection(*range(1, 85), bulk=True)
        self.press(window.forward)
        self.assertEqual(tuple(window.thumbnail_items), tuple(range(73, 85)))
        self.assert_selection(*range(1, 85), bulk=True)
        if screenshot := os.environ.get("QS1_GALLERY_SCREENSHOT"):
            self.wait_for(lambda: all(item.data(THUMBNAIL) is not None for item in window.thumbnail_items.values()))
            self.assertTrue(window.grab().save(screenshot))
        click_image(window, 79, Qt.ControlModifier)
        self.assert_selection(*(number for number in range(1, 85) if number != 79), bulk=True)
        click_image(window, 81)
        self.assert_selection(81)
        self.press(window.back)
        self.assert_selection()

        window.search.setText("080")
        self.press("select_all")
        self.assert_selection(80, bulk=True)
        click_image(window, 80)
        self.assert_selection(80)
        self.press("clear")
        self.assert_selection()
        print(f"Qt GUI platform: {self.app.platformName()} · 84 images · 36/36/12")

    def accept_modal(self, dialog_type):
        def accept():
            modal = self.app.activeModalWidget()
            if isinstance(modal, dialog_type):
                modal.accept()

        QTimer.singleShot(75, accept)

    def test_training_list_and_operations_only_use_intended_ids(self):
        before = {}
        for image_id in (1, 37):
            row, = self.catalog.images_by_id([image_id])
            image = self.catalog.original(row)
            original_json = (self.root / "한글 원본" / row["name"]).with_suffix(".json")
            write_json(original_json, {"imagePath": row["name"], "imageWidth": 200, "imageHeight": 140,
                                       "shapes": [{"label": "찍힘", "shape_type": "rectangle",
                                                   "points": [[30, 15], [70, 50]]}]})
            self.assertFalse(import_labels(self.catalog, original_json, "json")["errors"])
            before[image_id] = (image, digest(image), original_json, digest(original_json))
        self.catalog.patch_images(before, {"category": "unknown"})
        self.assertEqual([row["category"] for row in self.catalog.images_by_id(before)], ["unknown", "unknown"])
        self.show_gallery()
        window = self.window
        click_image(window, 1)
        self.accept_modal(TrainingImages)
        self.press("training")
        self.assertEqual(window.train_scope.options()["image_ids"], frozenset({1}))
        self.press(window.forward)
        self.assert_selection()
        self.assertEqual(window.train_scope.options()["image_ids"], frozenset({1}))
        click_image(window, 37)
        self.assert_selection(37)
        self.accept_modal(TrainingImages)
        self.press("training")
        self.assertEqual(window.train_scope.options()["image_ids"], frozenset({1, 37}))

        window.annotation_mode.setCurrentIndex(window.annotation_mode.findData("expert"))
        with patch.object(window, "begin_annotation") as launch:
            self.press("label")
        launch.assert_called_once_with(frozenset({37}), active_image_id=37)

        self.press("bad")
        previous, selected = self.catalog.images_by_id([1, 37])
        self.assertEqual((previous["category"], selected["category"]), ("unknown", "bad"))
        self.assertEqual(window.selection_fields["외관 품질"].text(), "불량")
        self.accept_modal(QInputDialog)
        with patch("qs1_studio.ui_data.confirm", return_value=True):
            self.press("reset")
        self.wait_for(lambda: bool(self.reports))
        (_, backup), = available_restores(self.catalog)
        self.assertEqual([entry["image_id"] for entry in backup["images"]], [37])
        first, second = self.catalog.images_by_id([1, 37])
        self.assertEqual(first, previous)
        self.assertIsNone(second["label"])
        self.assertEqual(window.train_scope.options()["image_ids"], frozenset({1, 37}))

        with patch("qs1_studio.ui_data.confirm", return_value=True):
            self.press("delete")
        self.assert_selection()
        self.assertEqual(self.catalog.images_by_id([1, 37]), [previous])
        for image, sha, label, label_sha in before.values():
            self.assertEqual(digest(image), sha)
            self.assertEqual(digest(label), label_sha)


if __name__ == "__main__":
    unittest.main()
