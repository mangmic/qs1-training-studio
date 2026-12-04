"""Aspect-preserving image preview with native panning and label overlays."""
from PySide6.QtCore import QRectF, QSizeF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QGraphicsScene, QGraphicsView, QLabel, QVBoxLayout, QWidget)

from .core import StudioError, image_load
from .datasets import parse_yolo
from .marking import MARK_DISPLAY, marking_annotation
from .review_status import ReviewPolicy
from .ui_support import buttons


def annotation_boxes(row, classes):
    for label, names, tint in ((row["label"], classes, "#69f3cf"), (row["mark_label"], [MARK_DISPLAY], "#ffd277")):
        try:
            boxes = parse_yolo(label or "", len(names))
        except StudioError:
            continue
        for index, x, y, width, height in boxes:
            yield names[index], tint, QRectF(x-width/2, y-height/2, width, height)


class SelectedPreview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(185)
        self.show_result(QImage(), "이미지를 한 장 선택해 주세요.")

    def show_result(self, image, message, row=None, classes=()):
        self.image, self.message = image, message
        self.boxes = list(annotation_boxes(row, classes)) if row else []
        self.setAccessibleName(message or "선택 이미지 미리보기")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#182436"))
        if self.image.isNull():
            painter.setPen(QColor("#e0ebf9"))
            painter.drawText(self.rect().adjusted(10, 10, -10, -10), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        bounds = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        fitted = QRectF(0, 0, *self.image.size().toTuple())
        fitted.setSize(QSizeF(fitted.size()).scaled(bounds.size(), Qt.KeepAspectRatio))
        fitted.moveCenter(bounds.center())
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(fitted, self.image)
        for _, tint, box in self.boxes:
            painter.setPen(QPen(QColor(tint), 2))
            painter.drawRect(QRectF(fitted.x() + box.x()*fitted.width(), fitted.y() + box.y()*fitted.height(),
                                    box.width()*fitted.width(), box.height()*fitted.height()))


class ZoomView(QGraphicsView):
    def __init__(self, parent):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.fit = True

    def fit_image(self):
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.fit = True

    def original(self):
        self.fit = False
        self.resetTransform()
        self.centerOn(self.sceneRect().center())

    def wheelEvent(self, event):
        if not self.sceneRect().isEmpty():
            ratio = 1.2 if event.angleDelta().y() > 0 else 1/1.2
            scale = self.transform().m11() * ratio
            if .02 <= scale <= 24:
                self.fit = False
                self.scale(ratio, ratio)
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fit:
            self.fit_image()


class ImagePreview(QDialog):
    def __init__(self, parent, catalog, rows, current):
        super().__init__(parent)
        self.setWindowTitle("검사 이미지 미리보기")
        self.resize(1100, 740)
        self.catalog, self.rows, self.index = catalog, rows, current
        self.classes = catalog.classes()
        self.review_policy = ReviewPolicy(catalog)
        layout = QVBoxLayout(self)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.view = ZoomView(self)
        layout.addWidget(self.view, 1)
        bar = buttons(("이전 이미지", lambda: self.move(-1)), ("다음 이미지", lambda: self.move(1)),
                      ("화면에 맞춤", self.view.fit_image), ("원본 배율", self.view.original))
        self.previous, self.next = bar.itemAt(0).widget(), bar.itemAt(1).widget()
        self.overlay = QCheckBox("라벨 상자 표시")
        self.overlay.setChecked(True)
        self.overlay.stateChanged.connect(self.draw)
        bar.insertWidget(4, self.overlay)
        layout.addLayout(bar)
        self.draw()

    def move(self, offset):
        self.index = max(0, min(len(self.rows) - 1, self.index + offset))
        self.draw()

    def draw(self):
        row = self.rows[self.index]
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index < len(self.rows)-1)
        self.view.scene().clear()
        try:
            image = image_load(self.catalog.original(row))
            h, w = image.shape[:2]
            qimage = QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888)
            self.view.scene().addPixmap(QPixmap.fromImage(qimage))
            self.view.setSceneRect(QRectF(0, 0, w, h))
            marking_status = marking_annotation(row, applicable=self.review_policy.marking_applicable(row))
            self.detail.setText(f"{row['name']} · {self.index+1}/{len(self.rows)} · {w} × {h} 픽셀 · {marking_status}")
            if self.overlay.isChecked():
                for name, tint, box in annotation_boxes(row, self.classes):
                    self.draw_box(name, tint, box.x()*w, box.y()*h, box.width()*w, box.height()*h)
            self.view.fit_image()
        except (OSError, StudioError) as exc:
            self.detail.setText(f"{row['name']} · {exc}")

    def draw_box(self, title, tint, left, top, width, height):
        pen = QPen(QColor(tint), 2)
        pen.setCosmetic(True)
        self.view.scene().addRect(QRectF(left, top, width, height), pen)
        text = self.view.scene().addSimpleText(title, QFont("Malgun Gothic", 10))
        text.setBrush(QColor(tint))
        text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
        text.setPos(left, top)
