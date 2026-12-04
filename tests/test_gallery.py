import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGraphicsPolygonItem, QGraphicsRectItem

from qs1_studio.core import StudioError, digest, write_json
from qs1_studio.datasets import import_labels
from qs1_studio.marking import MarkPolicy, mark_policy_key
from qs1_studio.store import Catalog
from qs1_studio.ui import StudioWindow
from qs1_studio.ui_data import ROW, THUMBNAIL, THUMBNAIL_STATE
from qs1_studio.ui_label_review import LabelReviewDialog
from qs1_studio.ui_marking import MarkPolicyDialog
from qs1_studio.ui_preview import ImagePreview
from qs1_studio.ui_views import PixelRegions
from tests.test_gallery_selection import close_gallery


class GalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="QS1 한글 썸네일 ")
        self.root = Path(self.temp.name)
        self.catalog = Catalog(self.root / "이미지 자료")
        self.window = None

    def tearDown(self):
        if self.window:
            close_gallery(self.window)
        self.temp.cleanup()

    def bmp(self, number, width=2048, height=2048, category="good"):
        path = self.root / f"검사 시편 {number}.bmp"
        image = np.full((height, width, 3), (35, 103, 221), np.uint8)
        text = np.full((54, 360, 3), (35, 103, 221), np.uint8)
        cv2.putText(text, "P0128", (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (220, 230, 250), 2)
        if width >= 800 and height >= 800:
            image[200:560, 900:954] = cv2.rotate(text, cv2.ROTATE_90_CLOCKWISE)
        cv2.putText(image, str(number), (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 1)
        path.write_bytes(cv2.imencode(".bmp", image)[1].tobytes())
        self.assertTrue(self.catalog.import_image(path, category, "QS1", position="정면"))
        return path

    def open_gallery(self):
        self.window = StudioWindow(self.catalog.root)
        self.window.nav.setCurrentRow(1)
        self.window.show()
        self.application.processEvents()

    def test_rotation_preview_and_confirmation_preserve_original_annotation(self):
        image = self.bmp(1, 320, 240, category="bad")
        label = image.with_suffix(".json")
        write_json(label, {"imageWidth": 320, "imageHeight": 240, "imagePath": image.name, "shapes": [
            {"label": "불량", "shape_type": "rotation", "direction": .25,
             "points": [[45, 40], [90, 60], [75, 95], [30, 75]]}]})
        before = digest(label)
        report = import_labels(self.catalog, self.root, "json")
        request, = report["reviews"]
        dialog = LabelReviewDialog(None, self.catalog, request)
        self.addCleanup(dialog.close)
        self.assertTrue(any(isinstance(item, QGraphicsPolygonItem) for item in dialog.view.scene().items()))
        proposed, = [item for item in dialog.view.scene().items() if isinstance(item, QGraphicsRectItem)]
        self.assertEqual((proposed.rect().width(), proposed.rect().height()), (60., 55.))
        self.assertIn("회전된 직사각형 라벨", import_labels(self.catalog, self.root, "json")["errors"][0])
        dialog.confirm()
        self.assertEqual(import_labels(self.catalog, self.root, "json")["errors"], [])
        self.assertEqual(before, digest(label))

    def await_result(self, predicate):
        for _ in range(400):
            QTest.qWait(10)
            if predicate():
                return
        self.fail("이미지 UI의 백그라운드 작업이 끝나지 않았습니다.")

    def tile(self, index=0):
        item = self.window.gallery.item(index)
        self.await_result(lambda: item.data(THUMBNAIL_STATE) != "썸네일 불러오는 중")
        return item

    def test_bmp_pixels_are_painted_and_selected_preview_keeps_vertical_annotation(self):
        source = self.bmp(1)
        write_json(source.with_suffix(".json"), {"imagePath": source.name, "imageWidth": 2048, "imageHeight": 2048,
                    "shapes": [{"label": "laser_mark", "shape_type": "rectangle", "points": [[900, 200], [954, 560]]}]})
        self.assertEqual(import_labels(self.catalog, self.root, "json")["updated"], 1)
        self.open_gallery()
        item = self.tile()
        image = item.data(THUMBNAIL)
        self.assertEqual(image.size().toTuple(), (300, 300))
        cell = self.window.gallery.visualItemRect(item)
        self.assertEqual(cell.size(), self.window.gallery.gridSize())
        self.assertGreater(self.window.gallery.viewport().grab().toImage().pixelColor(cell.center()).red(), 180)
        self.window.gallery.setCurrentItem(item)
        preview = self.window.selected_preview
        self.await_result(lambda: not preview.image.isNull())
        self.assertGreater(preview.grab().toImage().pixelColor(preview.rect().center()).red(), 180)
        self.assertEqual(self.window.selection_fields["마킹 유무"].text(), "마킹 있음")
        self.assertEqual(self.window.selection_fields["마킹 검수 상태"].text(), "완료")
        self.assertEqual(self.window.selection_fields["외관 라벨 수"].text(), "0")
        self.assertEqual(self.window.selection_fields["전체 작업 상태"].text(), "외관 라벨링 필요")
        self.assertGreater(preview.boxes[0][2].height(), preview.boxes[0][2].width())
        dialog = ImagePreview(self.window, self.catalog, self.catalog.images(), 0)
        overlays = [item.rect() for item in dialog.view.scene().items() if isinstance(item, QGraphicsRectItem)]
        self.assertEqual(len(overlays), 1)
        self.assertAlmostEqual(overlays[0].width(), 54, places=5)
        self.assertAlmostEqual(overlays[0].height(), 360, places=5)

    def test_cache_reload_and_corruption_recovery(self):
        self.bmp(3, 640, 1280)
        row, = self.catalog.images()
        cache = self.catalog.thumbnail(row)
        cache.write_bytes(b"broken cache")
        self.open_gallery()
        item = self.tile()
        self.assertEqual(item.data(THUMBNAIL_STATE), "캐시 손상 복구")
        self.assertEqual(item.data(THUMBNAIL).size().toTuple(), (150, 300))
        self.assertTrue(cache.read_bytes().startswith(b"\xff\xd8"))
        with patch("qs1_studio.ui_images.image_decode", side_effect=AssertionError("캐시 우선 사용")):
            self.window.refresh_gallery()
            item = self.tile()
            self.assertEqual(item.data(THUMBNAIL_STATE), "")
            self.assertFalse(item.data(THUMBNAIL).isNull())

    def test_failed_thumbnail_and_preview_report_reason(self):
        self.bmp(4, 640, 480)
        row, = self.catalog.images()
        cache = self.catalog.thumbnail(row)
        cache.unlink()
        with patch("qs1_studio.ui_images.thumbnail_jpeg", side_effect=StudioError("인코딩 오류")):
            self.open_gallery()
            self.assertEqual(self.tile().data(THUMBNAIL_STATE), "썸네일 생성 실패")
        self.catalog.original(row).unlink()
        self.catalog.counterpart(row).unlink()
        cache.write_bytes(b"broken cache")
        self.window.refresh_gallery()
        item = self.tile()
        self.assertTrue(item.data(THUMBNAIL).isNull())
        self.assertEqual(item.data(THUMBNAIL_STATE), "캐시 손상 · 이미지 로드 실패")
        self.assertIn("이미지 로드 실패", item.toolTip())
        viewport = self.window.gallery.viewport().grab().toImage()
        area = self.window.gallery.visualItemRect(item).adjusted(12, 12, -12, -49)
        self.assertTrue(any(viewport.pixelColor(x, y).red() > 190 and viewport.pixelColor(x, y).green() < 175
                            for y in range(area.top(), area.bottom()) for x in range(area.left(), area.right())))
        self.window.gallery.setCurrentItem(item)
        self.await_result(lambda: self.window.selected_preview.message == "이미지 로드 실패")

    def test_filter_pagination_deselection_and_slider_keep_visible_images(self):
        for number in range(5):
            self.bmp(number, width=480, height=640, category="bad" if number in (2, 4) else "good")
        self.open_gallery()
        window = self.window
        window.page_size = 2
        window.refresh_gallery()
        first = self.tile()
        self.assertEqual(first.data(ROW)["id"], 1)
        before = window.gallery.visualItemRect(first).size()
        window.thumb_size.setValue(270)
        self.application.processEvents()
        self.assertGreater(window.gallery.visualItemRect(first).width(), before.width())
        window.advance_images(1)
        second_page = self.tile()
        self.assertEqual(second_page.data(ROW)["id"], 3)
        self.assertFalse(second_page.data(THUMBNAIL).isNull())
        window.category_filter.setCurrentIndex(window.category_filter.findData("bad"))
        self.assertEqual(window.image_page, 0)
        self.assertEqual(window.gallery.count(), 2)
        for index in range(2):
            self.assertEqual(self.tile(index).data(ROW)["category"], "bad")
        window.gallery.setCurrentItem(window.gallery.item(1))
        self.await_result(lambda: not window.selected_preview.image.isNull())
        self.assertEqual(window.selection_fields["외관 품질"].text(), "불량")
        window.deselect_gallery()
        self.assertTrue(window.selected_preview.image.isNull())

    def test_roi_editor_shows_and_saves_vertical_template(self):
        image = self.bmp(6)
        self.open_gallery()
        dialog = MarkPolicyDialog(self.window, "QS1", MarkPolicy.from_config({}))
        self.assertEqual(dialog.orientation.currentText(), "세로")
        dialog.view.open_image(image)
        dialog.set_direction_example()
        roi = dialog.view.overlays[0].rect()
        self.assertGreater(roi.height(), roi.width())
        dialog.save()
        self.catalog.set(mark_policy_key("QS1"), dialog.policy.config())
        self.assertEqual(self.window.mark_policy("QS1").orientation, "vertical")
        self.assertEqual(list(self.window.mark_policy("QS1").roi), list(dialog.view.boxes[0]))

    def test_camera_roi_editor_mouse_draw_and_numeric_save(self):
        image = self.bmp(7)
        self.open_gallery()
        dialog = PixelRegions(self.window, image,
                              {"size": [2048, 2048], "product_roi": [0, 0, 2048, 2048],
                               "mark_roi": None, "marking": True})
        dialog.show()
        dialog.kind.setCurrentIndex(1)
        self.application.processEvents()
        view = dialog.view
        a, b = map(view.mapFromScene, (QPointF(900, 180), QPointF(963, 600)))
        QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, a)
        QTest.mouseMove(view.viewport(), b)
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, b)
        coords = [field.value() for field in dialog.values]
        self.assertGreater(coords[3]-coords[1], coords[2]-coords[0])
        for value, field in zip((896, 198, 956, 565), dialog.values):
            field.setValue(value)
        dialog.apply_fields()
        dialog.save()
        self.assertEqual(dialog.entry["mark_roi"], [896, 198, 956, 565])
        self.assertEqual(dialog.entry["product_roi"], [0, 0, 2048, 2048])


if __name__ == "__main__":
    unittest.main()
