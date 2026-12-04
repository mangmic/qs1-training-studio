"""Exercise the compact gallery layout and its menus using an isolated catalog."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QFileDialog, QInputDialog, QMenu, QMessageBox, QPushButton, QScrollArea

from qs1_studio.annotations import prepare_session, session_image_path
from qs1_studio.core import digest, write_json
from qs1_studio.store import Catalog
from qs1_studio.ui_data import THUMBNAIL
from qs1_studio.ui_preview import ImagePreview
from tests.test_fixed_roi import picture
from tests.test_gallery_selection import click_gallery_menu, click_image, close_gallery, make_gallery, open_gallery


class GalleryLayoutTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        temp = tempfile.TemporaryDirectory(prefix="QS1 이미지 화면 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.errors, self.reports = [], []

    def show_gallery(self, catalog):
        self.window = open_gallery(catalog)
        self.window.show_report = lambda *report: self.reports.append(report)
        self.window.show_error = self.errors.append
        self.addCleanup(close_gallery, self.window)
        return self.window

    def wait_for(self, predicate):
        for _ in range(200):
            if predicate():
                return
            QTest.qWait(20)
        self.fail(f"화면 갱신 시간 초과 · {self.errors} · {self.reports}")

    def trigger(self, menu, key):
        action = next(action for action in menu.actions() if action.objectName() == key)
        self.assertTrue(action.isEnabled())
        menu.setActiveAction(action)
        QTest.keyClick(menu, Qt.Key_Return)
        QTest.qWait(25)

    def context(self, image_id):
        gallery = self.window.gallery
        item = self.window.thumbnail_items[image_id]
        gallery.scrollToItem(item)
        QTest.qWait(20)
        viewport = gallery.viewport()
        point = gallery.visualItemRect(item).center()
        QTest.mouseClick(viewport, Qt.RightButton, pos=point)
        self.app.processEvents()
        if not isinstance(self.app.activePopupWidget(), QMenu):
            # Qt's test mouse events do not emit the OS context event on every platform.
            self.app.sendEvent(viewport, QContextMenuEvent(QContextMenuEvent.Mouse, point, viewport.mapToGlobal(point)))
        menu = self.app.activePopupWidget()
        self.assertIsInstance(menu, QMenu)
        return menu

    def test_windows_layout_two_sizes_filters_counters_and_details(self):
        catalog = make_gallery(self.root)
        catalog.patch_images([1], {"category": "good", "position": "상면", "product": "상면 검증",
                                   "mark_status": "absent", "presence_status": "present", "capture_id": "검증 촬영"})
        catalog.verify_background([1])
        catalog.set_label_errors({2: "검수 테스트 오류"})
        window = self.show_gallery(catalog)
        toolbar = window.gallery_toolbar
        self.assertEqual([toolbar.itemAt(i).widget().text() for i in range(toolbar.count()-1)],
                         ["가져오기", "라벨링", "양품 확인", "정보 수정", "학습 목록 추가", "더보기"])
        self.assertNotIsInstance(window.stack.currentWidget(), QScrollArea)
        for caption in ("전체 이미지 84장", "작업 완료 1장", "작업 필요 82장", "라벨 오류 1장"):
            self.assertIn(caption, window.annotation_summary.text())
        self.assertFalse(window.annotation_detail.isVisible())
        statistics = next(button for button in window.findChildren(QPushButton) if button.text() == "검수 통계")
        QTest.mouseClick(statistics, Qt.LeftButton)
        self.assertTrue(window.annotation_detail.isVisible())
        self.assertIn("제품 유무 확인 완료 1장", window.annotation_detail.text())
        QTest.mouseClick(statistics, Qt.LeftButton)

        sizes = [(1366, 768), (1920, 1080)]
        screen = window.screen().geometry()
        work_area = window.screen().availableGeometry()
        tested = []
        for width, height in sizes:
            if (width, height) == (screen.width(), screen.height()):
                window.showMaximized()
            else:
                window.resize(width, height - (screen.height() - work_area.height()))
            QTest.qWait(70)
            self.assertLessEqual(window.width(), width)
            self.assertGreaterEqual(window.width(), width - 18)
            self.assertGreaterEqual(window.height(), height - (screen.height() - work_area.height()) - 30)
            self.assertGreater(window.gallery.height(), 370)
            self.assertGreater(window.selected_preview.height(), 190)
            self.assertGreater(window.forward.mapTo(window, QPoint()).y(), window.gallery.mapTo(window, QPoint()).y())
            self.assertTrue(window.rect().contains(window.forward.mapTo(window, window.forward.rect().bottomRight())))
            tested.append(((width, height), (window.width(), window.height())))
            if directory := os.environ.get("QS1_LAYOUT_SCREEN_DIR"):
                click_image(window, 1)
                self.wait_for(lambda: not window.selected_preview.image.isNull() and
                              all(item.data(THUMBNAIL) is not None for item in window.thumbnail_items.values()))
                self.assertTrue(window.grab().save(str(Path(directory) / f"image-management-{width}x{height}.png")))
        click_image(window, 1)
        self.assertFalse(window.selection_fields["외관 라벨 수"].isVisible())
        QTest.mouseClick(window.details_button, Qt.LeftButton)
        self.assertTrue(window.selection_fields["외관 라벨 수"].isVisible())
        self.assertIn("검증 촬영", window.selection_details.text())

        QTest.mouseClick(window.filter_button, Qt.LeftButton)
        self.assertTrue(window.filter_panel.isVisible())
        window.direction_filter.setFocus()
        QTest.keyClick(window.direction_filter, Qt.Key_Down)
        self.assertEqual(window.direction_filter.currentData(), "정면")
        for control, key in ((window.category_filter, "good"), (window.mark_filter, "absent"),
                             (window.direction_filter, "상면"), (window.work_filter, "라벨링 완료"),
                             (window.product_filter, "상면 검증"), (window.presence_filter, "present")):
            control.setCurrentIndex(control.findData(key))
        self.assertEqual(set(window.thumbnail_items), {1})
        self.assertEqual(window.filter_button.text(), "필터 (6)")
        self.assertIn("검사 방향 · 상면", window.applied_filters.text())
        self.assertFalse(window.selected_ids)
        self.assertTrue(window.selected_preview.image.isNull())
        self.assertFalse(window.selection_details.text())
        reset = next(button for button in window.filter_panel.findChildren(QPushButton) if button.text() == "필터 초기화")
        QTest.mouseClick(reset, Qt.LeftButton)
        self.assertEqual(window.filter_button.text(), "필터")
        self.assertEqual(len(window.thumbnail_items), 36)
        QTest.mouseClick(window.filter_button, Qt.LeftButton)
        self.assertFalse(window.filter_panel.isVisible())
        self.assertFalse(self.errors)
        window.search.setText("검사 시편 081")
        self.wait_for(lambda: tuple(window.thumbnail_items) == (81,))
        self.assertIn("전체 이미지 84장", window.annotation_summary.text())
        print(f"Qt GUI platform: {self.app.platformName()} · screen / client {tested} · all filters / counters / preview")

    def test_import_results_original_preview_and_tag_management(self):
        catalog = Catalog(self.root / "스튜디오")
        catalog.set_classes(["찍힘"])
        window = self.show_gallery(catalog)
        source = self.root / "파일 가져오기.bmp"
        source.write_bytes(picture(7241))
        folder = self.root / "폴더 가져오기"
        folder.mkdir()
        second = folder / "두 번째.bmp"
        second.write_bytes(picture(7242))

        def accept_metadata():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QDialog):
                save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Save)
                QTest.mouseClick(save, Qt.LeftButton)

        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(source)], "")):
            QTimer.singleShot(100, accept_metadata)
            click_gallery_menu(window.import_button, "import_images")
            self.wait_for(lambda: len(self.reports) == 1)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
            QTimer.singleShot(100, accept_metadata)
            click_gallery_menu(window.import_button, "import_folder")
            self.wait_for(lambda: len(self.reports) == 2)
        first, other = catalog.images()
        self.assertEqual((first["name"], other["name"]), (source.name, second.name))
        session = prepare_session(catalog, [first])
        image = session_image_path(session, first["id"])
        write_json(image.with_suffix(".json"), {"imagePath": image.name, "imageWidth": 200, "imageHeight": 140,
                                                "shapes": [{"label": "찍힘", "shape_type": "rectangle", "points": [[20, 30], [65, 70]]}]})
        click_gallery_menu(window.import_button, "import_labels")
        self.wait_for(lambda: window.background is None and "새로 반영 1장" in window.label_report.toPlainText())
        self.assertTrue(catalog.images_by_id([first["id"]])[0]["label"])
        click_image(window, first["id"])
        previewed = []

        def close_preview():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, ImagePreview):
                previewed.append(dialog.rows[dialog.index]["id"])
                dialog.reject()

        QTimer.singleShot(100, close_preview)
        click_gallery_menu(window.more_button, "original")
        self.assertEqual(previewed, [first["id"]])
        catalog.patch_images([first["id"]], {"image_tag": "확인 전"})
        with patch.object(QInputDialog, "getItem", return_value=("확인 전", True)), \
                patch.object(QInputDialog, "getText", return_value=("확인 후", True)):
            click_gallery_menu(window.more_button, "tags")
        self.assertEqual(catalog.image_tags(), ["확인 후"])
        catalog.patch_images([other["id"]], {"category": "good"})
        window.images_changed()
        click_image(window, other["id"])
        with patch("qs1_studio.ui_data.confirm", return_value=True) as confirm:
            QTest.mouseClick(window.gallery_controls["verify_good"], Qt.LeftButton)
        self.assertIn("1장", confirm.call_args.args[-1])
        self.assertEqual(catalog.images_by_id([other["id"]])[0]["label"], "")
        self.assertEqual((digest(source), digest(second)), (first["sha"], other["sha"]))
        self.assertFalse(self.errors)

    def test_context_menu_excludes_cross_page_targets_and_confirms_deletion(self):
        catalog = make_gallery(self.root)
        catalog.patch_images([1], {"category": "bad"})
        window = self.show_gallery(catalog)
        click_gallery_menu(window.more_button, "select_pending")
        self.assertEqual(window.selected_ids, {1})
        self.trigger(self.context(1), "unknown")
        self.assertEqual(catalog.images_by_id([1])[0]["category"], "unknown")
        click_gallery_menu(window.more_button, "select_all")
        QTest.mouseClick(window.forward, Qt.LeftButton)
        menu = self.context(37)
        self.assertEqual(menu.actions()[0].text(), "현재 페이지 대상 1장")
        self.assertEqual(tuple(action.text() for action in menu.actions()[2:]),
                         ("라벨링", "이미지 정보 수정", "양품으로 분류", "불량으로 분류", "미분류", "학습 목록 추가",
                          "원본 이미지 보기", "라벨링 초기화", "라벨 오류 재검사", "이미지 삭제"))
        self.assertEqual(window.selected_ids, {37})
        self.trigger(menu, "bad")
        self.assertEqual([row["id"] for row in catalog.images("bad")], [37])
        click_image(window, 38, Qt.ControlModifier)
        menu = self.context(37)
        self.assertEqual(menu.actions()[0].text(), "현재 페이지 대상 2장")
        self.assertFalse(next(action for action in menu.actions() if action.objectName() == "original").isEnabled())

        confirmed = []

        def answer(button):
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                confirmed.append(dialog.text())
                QTest.mouseClick(dialog.button(button), Qt.LeftButton)

        QTimer.singleShot(85, lambda: answer(QMessageBox.No))
        self.trigger(menu, "delete")
        self.assertEqual(len(catalog.images()), 84)
        self.assertIn("선택한 2장", confirmed.pop())
        menu = self.context(39)
        self.assertEqual(window.selected_ids, {39})
        QTimer.singleShot(85, lambda: answer(QMessageBox.Yes))
        self.trigger(menu, "delete")
        self.assertIn("선택한 1장", confirmed.pop())
        self.assertEqual({row["id"] for row in catalog.images()}, set(range(1, 85)) - {39})
        self.assertTrue((self.root / "한글 원본" / "검사 시편 039.bmp").is_file())
        self.assertFalse(window.selected_ids)
        self.assertFalse(self.errors)
