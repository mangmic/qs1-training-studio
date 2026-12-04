"""Simplified controls for Studio's annotation review canvas and LabelMe workflow."""
from copy import deepcopy

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QKeySequence, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout,
                               QHBoxLayout, QKeySequenceEdit, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from .annotation_geometry import outline
from .classes import MARK_CLASS, is_mark
from .core import StudioError
from .review_status import COMPLETE, NOT_APPLICABLE, ReviewPolicy, appearance_review, marking_review, overall_status, presence_review
from .operator_annotations import save_operator, shapes_for
from .ui_preview import ZoomView
from .ui_support import buttons

SHORTCUTS = {"rectangle": ("사각형", "R"), "polygon": ("다각형", "P"), "save": ("저장", "Ctrl+S"),
             "undo": ("실행 취소", "Ctrl+Z"), "redo": ("다시 실행", "Ctrl+Y"),
             "delete": ("라벨 삭제", "Delete"), "save_next": ("저장 후 다음 이미지", "Ctrl+Return")}
POLYGON_DEFAULTS = {"스크래치", "이물", "단자변색", "찍힘"}


class OperatorCanvas(ZoomView):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.overlay = []
        self.draft = []
        self.drag = None
        self.pan = None
        self.setDragMode(self.DragMode.NoDrag)
        self.setMouseTracking(True)

    def point(self, event):
        p = self.mapToScene(event.position().toPoint())
        return [max(0.0, min(p.x(), self.sceneRect().width())),
                max(0.0, min(p.y(), self.sceneRect().height()))]

    def redraw(self):
        for item in self.overlay:
            self.scene().removeItem(item)
        self.overlay.clear()
        for index, shape in enumerate(self.editor.shapes):
            try:
                path = outline(shape, self.editor.row["width"], self.editor.row["height"])
            except StudioError:
                continue
            pen = QPen(QColor("#ffd277" if index == self.editor.selected else "#64ffe0"), 2)
            pen.setCosmetic(True)
            self.overlay.append(self.scene().addPolygon(QPolygonF([QPointF(*p) for p in path]), pen))
            name = "레이저 마킹" if is_mark(shape.get("label")) else shape.get("label", "")
            text = self.scene().addSimpleText(name)
            text.setBrush(pen.color())
            text.setFlag(text.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(*path[0])
            self.overlay.append(text)
            if index == self.editor.selected:
                for x, y in shape["points"]:
                    radius = 4 / max(.02, self.transform().m11())
                    self.overlay.append(self.scene().addEllipse(x-radius, y-radius, 2*radius, 2*radius, pen))
        for a, b in zip(self.draft, self.draft[1:]):
            pen = QPen(QColor("#ffd277"), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self.overlay.append(self.scene().addLine(*a, *b, pen))

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan = event.position()
            return
        point = self.point(event)
        mode = self.editor.tool
        if event.button() == Qt.RightButton and mode == "polygon":
            self.finish_polygon()
            return
        if event.button() != Qt.LeftButton:
            return
        if mode == "polygon":
            if self.draft and (self.mapFromScene(QPointF(*self.draft[0])) - event.position().toPoint()).manhattanLength() < 12:
                self.finish_polygon()
                return
            self.draft.append(point)
        elif mode == "rectangle":
            self.drag = ("draw", point, None, None)
        else:
            self.pick_shape(point, event.position().toPoint())
        self.redraw()

    def pick_shape(self, point, viewport):
        editor = self.editor
        order = range(len(editor.shapes)-1, -1, -1)
        if editor.selected is not None:
            order = [editor.selected, *(i for i in order if i != editor.selected)]
        for index in order:
            shape = editor.shapes[index]
            try:
                path = outline(shape, editor.row["width"], editor.row["height"])
            except StudioError:
                continue
            if shape["shape_type"] == "rotation":
                continue
            vertex = next((i for i, p in enumerate(path)
                           if (self.mapFromScene(QPointF(*p)) - viewport).manhattanLength() < 12), None)
            if vertex is not None or QPolygonF([QPointF(*p) for p in path]).containsPoint(QPointF(*point), Qt.OddEvenFill):
                editor.selected = index
                self.drag = ("edit", point, path, vertex)
                return
        editor.selected = None

    def mouseMoveEvent(self, event):
        if self.pan is not None:
            delta = event.position() - self.pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
            self.pan = event.position()
            return
        if self.drag and self.drag[0] == "draw":
            a, b = self.drag[1], self.point(event)
            self.draft = [a, [b[0], a[1]], b, [a[0], b[1]], a]
            self.redraw()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan = None
            return
        if event.button() != Qt.LeftButton or not self.drag:
            return
        mode, start, path, vertex = self.drag
        self.drag = None
        result = self.point(event)
        self.draft = []
        if abs(start[0]-result[0]) + abs(start[1]-result[1]) < .1:
            self.redraw()
            return
        if mode == "draw":
            self.editor.add_shape("rectangle", [start, result])
        else:
            self.editor.edit_shape(start, result, path, vertex)
        self.redraw()

    def finish_polygon(self):
        if len(self.draft) < 3:
            return
        self.editor.add_shape("polygon", self.draft)
        self.draft = []
        self.redraw()


class OperatorDialog(QDialog):
    def __init__(self, parent, ids, active_id, recipe=None):
        super().__init__(parent)
        self.catalog = parent.catalog
        self.review_policy = ReviewPolicy(self.catalog)
        self.ids, self.index = list(ids), list(ids).index(active_id)
        self.recipe = recipe
        self.expert_id = None
        self.history, self.future = [], []
        self.shapes, self.before, self.explicit = [], [], {}
        self.selected = None
        self.current_class = self.catalog.setting("operator_class", "")
        self.tool = self.catalog.setting("operator_tool", "rectangle")
        self.defaults = self.catalog.setting("operator_tools", {})
        self.keymap = self.catalog.setting("operator_keys", {})
        self.shortcuts = []
        self.group = None
        self.setWindowTitle("간편 라벨링")
        self.resize(1210, 800)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        layout.addWidget(self.status)
        panel = QHBoxLayout()
        self.canvas = OperatorCanvas(self)
        panel.addWidget(self.canvas, 1)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        self.task = QComboBox()
        for label, value in (("외관 및 마킹", "all"), ("외관만", "appearance"), ("마킹만", "marking")):
            self.task.addItem(label, value)
        side.addWidget(self.task)
        scroll = QScrollArea()
        classes = QWidget()
        classes.setStyleSheet("QPushButton:checked { background: #28515b; color: #cafff7; border: 2px solid #6cf2d2; }")
        self.class_layout = QGridLayout(classes)
        self.class_layout.setAlignment(Qt.AlignTop)
        scroll.setWidget(classes)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(230)
        scroll.setMaximumWidth(315)
        side.addWidget(scroll, 1)
        layout.addLayout(panel, 1)
        panel.addWidget(sidebar)
        self.current_label = QLabel()
        side.addWidget(self.current_label)
        side.addLayout(buttons(("클래스 기본 도구", self.set_default)))
        self.task.currentIndexChanged.connect(self.refresh_classes)
        layout.addLayout(buttons(("사각형", lambda: self.set_tool("rectangle")),
                                 ("다각형", lambda: self.set_tool("polygon")),
                                 ("선택 및 수정", lambda: self.set_tool("select")),
                                 ("선택 라벨 클래스 변경", self.relabel), ("라벨 삭제", self.delete_shape),
                                 ("실행 취소", self.undo), ("다시 실행", self.redo), ("화면에 맞춤", self.canvas.fit_image)))
        self.status_controls = QWidget()
        actions = QHBoxLayout(self.status_controls)
        self.normal = QPushButton("양품 확인")
        self.normal.clicked.connect(lambda: self.verify_status("category", "good"))
        actions.addWidget(self.normal)
        self.mark_buttons = []
        for caption, value in (("마킹 있음", "present"), ("마킹 없음", "absent"), ("미확인", "unknown")):
            button = QPushButton(caption)
            button.clicked.connect(lambda checked=False, state=value: self.verify_status("mark_status", state))
            actions.addWidget(button)
            self.mark_buttons.append(button)
        layout.addWidget(self.status_controls)
        layout.addLayout(buttons(("이전 이미지", lambda: self.move(-1)), ("다음 이미지", lambda: self.move(1)),
                                 ("저장", self.save), ("저장 후 다음 이미지", self.save_next),
                                 ("다음 미완료 이미지", self.next_unfinished), ("전문가 모드", self.expert)))
        self.guide = QLabel()
        layout.addWidget(self.guide)
        layout.addLayout(buttons(("단축키 설정", self.configure_keys), ("닫기", self.reject)))
        self.install_keys()
        QShortcut(QKeySequence("Ctrl+Escape"), self, activated=self.cancel_draft)
        self.load(self.index)

    def warn(self, message):
        QMessageBox.warning(self, "간편 라벨링 확인", str(message))

    def applicable(self, row):
        from .fixed_roi import match_regions
        view = None
        marking = self.review_policy.marking_applicable(row)
        if self.recipe:
            try:
                regions = match_regions(self.recipe, row)
                if regions:
                    view = next(v for v in self.recipe["views"] if v["id"] == regions[0]["view"])
                    marking = self.review_policy.marking_applicable(row, regions=regions)
            except StudioError:
                pass
        return view, marking

    def refresh_classes(self):
        from .fixed_roi import class_enabled, hook_class_id

        records = self.catalog.class_records()
        hook = hook_class_id(records)
        view, marking = self.applicable(self.row)
        domain = self.task.currentData()
        names = [(record["name"], record["name"]) for record in records if record["active"] and domain != "marking"
                 and (not view or class_enabled(view, record, hook))]
        if domain != "appearance" and marking:
            names.append((MARK_CLASS, "레이저 마킹"))
        while self.class_layout.count():
            self.class_layout.takeAt(0).widget().deleteLater()
        if self.group is not None:
            self.group.deleteLater()
        if self.current_class not in dict(names):
            self.current_class = names[0][0] if names else ""
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        for index, (class_name, text) in enumerate(names):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setMinimumHeight(43)
            self.group.addButton(button)
            self.class_layout.addWidget(button, index//2, index%2)
            button.setChecked(class_name == self.current_class)
            button.clicked.connect(lambda checked=False, name=class_name: self.choose_class(name))
        self.normal.setVisible(domain != "marking")
        for button in self.mark_buttons:
            button.setVisible(domain != "appearance" and marking)
        self.update_status()

    def choose_class(self, name):
        if self.canvas.draft or self.canvas.drag:
            self.refresh_classes()
            self.warn("현재 도형을 완료하거나 Ctrl+Esc로 그리기를 취소해 주세요.")
            return
        self.current_class = name
        self.catalog.set("operator_class", name)
        self.set_tool(self.defaults.get(name, "polygon" if name in POLYGON_DEFAULTS else "rectangle"))

    def set_tool(self, tool):
        if self.canvas.draft or self.canvas.drag:
            self.warn("현재 도형을 완료하거나 Ctrl+Esc로 그리기를 취소해 주세요.")
            return
        self.tool = tool
        self.catalog.set("operator_tool", tool)
        self.canvas.redraw()
        self.update_status()

    def cancel_draft(self):
        self.canvas.draft.clear()
        self.canvas.drag = None
        self.canvas.redraw()
        self.update_status()

    def set_default(self):
        if self.current_class and self.tool in {"rectangle", "polygon"}:
            self.defaults[self.current_class] = self.tool
            self.catalog.set("operator_tools", self.defaults)
            self.status.setText("현재 클래스의 기본 도구를 저장했습니다.")

    def install_keys(self):
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self.shortcuts.clear()
        commands = {"rectangle": lambda: self.set_tool("rectangle"), "polygon": lambda: self.set_tool("polygon"),
                    "save": self.save, "undo": self.undo, "redo": self.redo,
                    "delete": self.delete_shape, "save_next": self.save_next}
        descriptions = []
        for key, (label, default) in SHORTCUTS.items():
            sequence = self.keymap.get(key, default)
            if sequence:
                shortcut = QShortcut(QKeySequence(sequence), self, context=Qt.WidgetWithChildrenShortcut)
                shortcut.activated.connect(commands[key])
                self.shortcuts.append(shortcut)
                descriptions.append(f"{sequence} {label}")
        self.guide.setText(" · ".join(descriptions) +
                           "\n휠 확대 · 가운데 버튼 이동 · 다각형 첫 점 또는 오른쪽 버튼으로 완성 · Ctrl+Esc 그리기 취소")

    def configure_keys(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("간편 모드 단축키")
        form = QFormLayout(dialog)
        edits = {}
        for key, (label, default) in SHORTCUTS.items():
            edits[key] = QKeySequenceEdit(QKeySequence(self.keymap.get(key, default)))
            edits[key].setMaximumSequenceLength(1)
            form.addRow(label, edits[key])
        controls = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        controls.button(QDialogButtonBox.Save).setText("저장")
        controls.button(QDialogButtonBox.Cancel).setText("취소")
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)
        try:
            if dialog.exec():
                keys = {key: edit.keySequence().toString(QKeySequence.PortableText) for key, edit in edits.items()}
                active = [value for value in keys.values() if value]
                if len(set(active)) != len(active):
                    self.warn("같은 단축키를 여러 명령에 지정할 수 없습니다.")
                    return
                self.keymap = keys
                self.catalog.set("operator_keys", keys)
        finally:
            self.install_keys()

    def update_status(self):
        if not hasattr(self, "row"):
            return
        pending = " · 저장 대기" if self.dirty() else ""
        appearance = appearance_review(self.row, self.review_policy.records)
        mark = marking_review(self.row, applicable=self.applicable(self.row)[1])
        presence = presence_review(self.row, applicable=any(region["task"] == "presence"
                                      for region in self.review_policy.fixed_regions(self.row)))
        self.status.setText(f"{self.index+1}/{len(self.ids)} · {self.row['name']} · {overall_status(appearance, mark, presence)} · "
                            f"외관 {appearance.caption} · 마킹 {mark.caption} · 제품 유무 {presence.caption}{pending}")
        name = "레이저 마킹" if is_mark(self.current_class) else self.current_class or "미선택"
        self.current_label.setText(f"{name} · " + {"polygon": "다각형", "rectangle": "사각형", "select": "선택 및 수정"}[self.tool])

    def load(self, index):
        from .ui_label_review import load_annotation_canvas

        rows = self.catalog.images_by_id([self.ids[index]])
        if len(rows) != 1:
            raise StudioError("등록된 이미지를 찾을 수 없습니다.")
        row, = rows
        path = self.catalog.original(row)
        shapes = shapes_for(self.catalog, row)
        load_annotation_canvas(self.canvas, path, row)
        self.row, self.image_path, self.index = row, path, index
        self.shapes, self.before, self.explicit = shapes, deepcopy(shapes), {}
        self.history.clear()
        self.future.clear()
        self.canvas.overlay.clear()
        self.canvas.draft.clear()
        self.canvas.drag = None
        self.selected = None
        self.refresh_classes()
        self.canvas.redraw()

    def dirty(self):
        return self.shapes != self.before or bool(self.explicit or self.canvas.draft or self.canvas.drag)

    def checkpoint(self):
        self.history.append((deepcopy(self.shapes), dict(self.explicit)))
        self.future.clear()

    def replay(self, source, target):
        if source:
            target.append((deepcopy(self.shapes), dict(self.explicit)))
            self.shapes, self.explicit = source.pop()
            self.selected = None
            self.canvas.draft.clear()
            self.canvas.redraw()
            self.update_status()

    def undo(self):
        if self.canvas.draft and self.tool == "polygon":
            self.canvas.draft.pop()
            self.canvas.redraw()
        else:
            self.replay(self.history, self.future)

    def redo(self):
        self.replay(self.future, self.history)

    def add_shape(self, kind, points):
        if not self.current_class:
            self.warn("클래스를 선택해 주세요.")
            return
        shape = {"label": self.current_class, "shape_type": kind, "flags": {}, "group_id": None,
                 "points": [list(point) for point in points]}
        self.replace_shape(shape)

    def replace_shape(self, shape, index=None):
        try:
            outline(shape, self.row["width"], self.row["height"])
        except StudioError as exc:
            self.warn(exc)
            return
        self.checkpoint()
        if index is None:
            self.selected = len(self.shapes)
            self.shapes.append(shape)
        else:
            self.shapes[index] = shape
        self.canvas.redraw()
        self.update_status()

    def relabel(self):
        if self.selected is not None and self.current_class:
            self.replace_shape({**self.shapes[self.selected], "label": self.current_class}, self.selected)

    def edit_shape(self, start, result, path, vertex):
        shape = self.shapes[self.selected]
        if vertex is None:
            size = self.row["width"], self.row["height"]
            delta = [max(-min(point[i] for point in path),
                         min(size[i] - max(point[i] for point in path), result[i] - start[i])) for i in (0, 1)]
            points = [[x+delta[0], y+delta[1]] for x, y in shape["points"]]
        elif shape["shape_type"] == "rectangle":
            points = [result, list(path[(vertex+2) % 4])]
        else:
            points = deepcopy(shape["points"])
            points[vertex] = result
        self.replace_shape({**shape, "points": points}, self.selected)

    def delete_shape(self):
        if self.selected is not None:
            self.checkpoint()
            self.shapes.pop(self.selected)
            self.selected = None
            self.canvas.redraw()
            self.update_status()

    def verify_status(self, field, status):
        old = dict(self.explicit)
        self.explicit[field] = status
        if not self.save():
            self.explicit = old
            self.update_status()

    def save(self):
        if self.canvas.draft or self.canvas.drag:
            self.warn("그리는 중인 도형을 완료하거나 취소한 뒤 저장해 주세요.")
            return False
        try:
            self.row = save_operator(self.catalog, self.row, self.ids[self.index], self.image_path,
                                     self.before, self.shapes, self.explicit)
        except (OSError, ValueError) as exc:
            self.warn(exc)
            return False
        self.before = deepcopy(self.shapes)
        self.explicit.clear()
        self.update_status()
        return True

    def save_next(self):
        if self.save():
            self.move(1)

    def can_leave(self):
        if not self.dirty():
            return True
        alert = QMessageBox(QMessageBox.Question, "저장하지 않은 라벨", "이 이미지의 변경 내용이 남아 있습니다.", parent=self)
        save = alert.addButton("저장", QMessageBox.AcceptRole)
        discard = alert.addButton("변경 취소", QMessageBox.DestructiveRole)
        alert.addButton("현재 이미지 계속 편집", QMessageBox.RejectRole)
        alert.exec()
        return self.save() if alert.clickedButton() is save else alert.clickedButton() is discard

    def open_index(self, index):
        if 0 <= index < len(self.ids) and index != self.index and self.can_leave():
            try:
                self.load(index)
            except (OSError, ValueError) as exc:
                self.warn(exc)

    def move(self, step):
        self.open_index(self.index+step)

    def next_unfinished(self):
        domain = self.task.currentData()
        rows = {row["id"]: row for row in self.catalog.images_by_id(self.ids)}
        for index in [*range(self.index+1, len(self.ids)), *range(self.index)]:
            row = rows.get(self.ids[index])
            if row and ((domain != "marking" and appearance_review(row, self.review_policy.records).state != COMPLETE)
                        or (domain != "appearance" and marking_review(row, applicable=self.applicable(row)[1]).state
                            not in {COMPLETE, NOT_APPLICABLE})):
                self.open_index(index)
                return
        self.status.setText("선택 목록에 다음 미완료 이미지가 없습니다.")

    def expert(self):
        if self.can_leave():
            self.expert_id = self.ids[self.index]
            self.accept()

    def reject(self):
        if self.can_leave():
            super().reject()
