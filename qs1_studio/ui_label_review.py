"""Preview original shapes and ask before storing a correction."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QMessageBox, QVBoxLayout

from .core import StudioError, image_load
from .label_review import (is_legacy_proposal, legacy_approvable, mapped_legacy_class,
                           review_document, review_key, save_review, shape_box, shape_points)
from .ui_data import note
from .ui_preview import ZoomView
from .ui_support import buttons


def load_annotation_canvas(view, path, row):
    frame = image_load(path)
    height, width = frame.shape[:2]
    if (width, height) != (row["width"], row["height"]):
        raise StudioError("이미지 해상도가 등록 정보와 다릅니다.")
    view.scene().clear()
    view.scene().addPixmap(QPixmap.fromImage(QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888)))
    view.setSceneRect(QRectF(0, 0, width, height))
    view.fit_image()


class LabelReviewDialog(QDialog):
    def __init__(self, parent, catalog, request):
        super().__init__(parent)
        self.catalog, self.request = catalog, request
        shape, row = request["shape"], request["row"]
        self.legacy = is_legacy_proposal(shape)
        records = catalog.class_records()
        self.mapped = mapped_legacy_class(shape, records)
        self.setWindowTitle(f"라벨 검토 · {row['name']}")
        self.resize(900, 650)
        layout = QVBoxLayout(self)
        layout.addWidget(note(f"{request['index']+1}번 · {request['message']}"))
        width, height = row["width"], row["height"]
        self.view = ZoomView(self)
        load_annotation_canvas(self.view, request["image"], row)
        scene = self.view.scene()
        points = shape_points(shape, width, height)
        a, b, c, d = shape_box(shape, width, height, convert=True)
        original = QPen(QColor("#ffcf70"), 2)
        original.setCosmetic(True)
        if len(points) == 2:
            scene.addRect(QRectF(a, b, c-a, d-b), original)
        else:
            scene.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]), original)
        try:
            shape_box(shape, width, height)
            self.convert = False
        except StudioError:
            self.convert = not self.legacy
        if self.convert:
            proposed = QPen(QColor("#68f2cd"), 2, Qt.DashLine)
            proposed.setCosmetic(True)
            scene.addRect(QRectF(a, b, c-a, d-b), proposed)
        self.bulk = {}
        if self.legacy:
            document, checksum, _ = review_document(request)
            self.bulk = legacy_approvable(document, row, records, catalog.setting(review_key(row, checksum), {}))
            other = QPen(QColor("#68f2cd"), 2, Qt.DashLine)
            other.setCosmetic(True)
            for index in self.bulk.keys() - {request["index"]}:
                x1, y1, x2, y2 = shape_box(document["shapes"][index], width, height)
                scene.addRect(QRectF(x1, y1, x2-x1, y2-y1), other)
        layout.addWidget(note("노란 선은 원본 도형입니다." + (" 청록 점선은 변환할 직사각형입니다." if self.convert else "")))
        if self.legacy:
            layout.addWidget(note("청록 점선은 이 이미지의 다른 일괄 승인 후보입니다. "
                                  "damage, label, pass는 각 도형을 보고 직접 분류해 주세요."))
        layout.addWidget(self.view, 1)
        self.region = QRectF(a, b, c-a, d-b).adjusted(-(c-a)*.4, -(d-b)*.4, (c-a)*.4, (d-b)*.4)
        layout.addLayout(buttons(("도형 확대", self.zoom_shape), ("화면에 맞춤", self.view.fit_image),
                                 ("원본 배율", self.view.original)))
        self.view.fit_image()
        form = QFormLayout()
        self.classes = QComboBox()
        self.classes.addItem("기존 클래스 선택" if self.legacy else "직접 새 클래스 등록", None)
        for name in catalog.annotation_classes():
            self.classes.addItem(name, name)
        self.classes.setCurrentIndex(max(0, self.classes.findData(self.mapped or shape.get("label"))))
        self.classes.setEnabled(not self.mapped)
        form.addRow("가져올 클래스", self.classes)
        self.new = QLineEdit(shape.get("label") or "")
        self.new.setEnabled(self.classes.currentData() is None)
        self.classes.currentIndexChanged.connect(lambda: self.new.setEnabled(self.classes.currentData() is None))
        if not self.legacy:
            form.addRow("새 클래스 이름", self.new)
        else:
            self.new.hide()
        layout.addLayout(form)
        controls = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        controls.button(QDialogButtonBox.Save).setText("이 후보 승인" if self.legacy else "확인한 수정 적용")
        if self.bulk:
            button = controls.addButton(f"현재 이미지 매핑 후보 {len(self.bulk)}건 승인", QDialogButtonBox.ActionRole)
            button.clicked.connect(self.confirm_bulk)
        controls.button(QDialogButtonBox.Cancel).setText("취소")
        controls.rejected.connect(self.reject)
        controls.accepted.connect(self.confirm)
        layout.addWidget(controls)

    def zoom_shape(self):
        self.view.fit = False
        self.view.fitInView(self.region, Qt.KeepAspectRatio)

    def confirm(self):
        original = self.classes.currentData()
        label = original if self.legacy else original or self.new.text().strip()
        try:
            if not label:
                raise StudioError("기존 클래스를 직접 선택해 주세요." if self.legacy else "클래스 이름을 입력해 주세요.")
            if not self.legacy and original is None and label not in self.catalog.annotation_classes():
                self.catalog.set_classes([*self.catalog.classes(), label])
            save_review(self.catalog, self.request, label, rectangle=self.convert, confirmed=True)
        except (OSError, StudioError) as exc:
            QMessageBox.warning(self, "라벨 수정 실패", str(exc))
            return
        self.accept()

    def confirm_bulk(self):
        names = ", ".join(dict.fromkeys(self.bulk.values()))
        if QMessageBox.question(self, "현재 이미지 후보 승인", f"현재 이미지의 매핑 후보 {len(self.bulk)}건을 승인할까요?\n{names}",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            save_review(self.catalog, self.request, None, bulk=True, confirmed=True)
        except (OSError, StudioError) as exc:
            QMessageBox.warning(self, "라벨 수정 실패", str(exc))
            return
        self.accept()
