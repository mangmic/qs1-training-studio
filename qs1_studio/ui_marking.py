"""Marking setup, visual ROI editing and production simulation in existing pages."""
import json
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QSplitter, QVBoxLayout, QWidget)

from .core import StudioError, digest, image_load, read_json
from .inspection import QS1Inspector
from .marking import MARK_ORIENTATIONS, MarkPolicy, configured_mark_policy, mark_policy_key
from .marking_data import build_mark_dataset, marking_plan
from .recipes import activate_recipe, export_recipe, recipe_key, recipes, save_recipe
from .ui_data import IMAGE_FILTER, combo, note, reveal
from .ui_preview import ZoomView
from .ui_support import buttons, confirm
from .ui_training import decimal
from .ui_training_scope import ScopeControl


class RegionView(ZoomView):
    region_changed = Signal()

    def __init__(self, parent, policy):
        super().__init__(parent)
        self.setDragMode(self.DragMode.NoDrag)
        self.boxes = [policy.roi, policy.valid_region]
        self.overlays = []
        self.active_region = 0
        self.drag = None
        self.changed = False
        self.pan_start = None
        self.readonly = False

    def open_image(self, path):
        image = image_load(path)
        h, w = image.shape[:2]
        self.scene().clear()
        self.scene().addPixmap(QPixmap.fromImage(QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888)))
        self.setSceneRect(0, 0, w, h)
        self.overlays = []
        colors = ("#5be5ff", "#ffca64", "#a5eb88", "#ff97d6")
        for index in range(len(self.boxes)):
            color = colors[index % len(colors)]
            pen = QPen(QColor(color), 2)
            pen.setCosmetic(True)
            self.overlays.append(self.scene().addRect(QRectF(), pen))
        self.redraw()
        self.fit_image()

    def redraw(self):
        width, height = self.sceneRect().width(), self.sceneRect().height()
        for box, item in zip(self.boxes, self.overlays):
            item.setVisible(box is not None)
            if box:
                x, y, right, bottom = box
                item.setRect(x * width, y * height, (right-x)*width, (bottom-y)*height)

    def scene_position(self, event):
        point = self.mapToScene(event.position().toPoint())
        bounds = self.sceneRect()
        return QPointF(min(bounds.width(), max(0., point.x())), min(bounds.height(), max(0., point.y())))

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan_start = event.position()
            return
        if self.readonly or event.button() != Qt.LeftButton or not self.overlays:
            return super().mousePressEvent(event)
        point = self.scene_position(event)
        current = self.overlays[self.active_region].rect()
        mode, handle = "draw", None
        if self.boxes[self.active_region] is not None and not event.modifiers() & Qt.ShiftModifier:
            corners = ((current.topLeft(), current.bottomRight()), (current.topRight(), current.bottomLeft()),
                       (current.bottomLeft(), current.topRight()), (current.bottomRight(), current.topLeft()))
            for corner, opposite in corners:
                if (self.mapFromScene(corner) - event.position().toPoint()).manhattanLength() <= 18:
                    mode, handle = "resize", opposite
                    break
            else:
                if current.contains(point):
                    mode = "move"
        self.drag = mode, handle, point, current
        self.changed = False

    def mouseMoveEvent(self, event):
        if self.pan_start is not None:
            delta = event.position() - self.pan_start
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            self.pan_start = event.position()
            return
        if self.drag is None:
            return super().mouseMoveEvent(event)
        mode, handle, origin, current = self.drag
        point = self.scene_position(event)
        bounds = self.sceneRect()
        if mode == "move":
            left = min(bounds.width() - current.width(), max(0., current.left() + point.x() - origin.x()))
            top = min(bounds.height() - current.height(), max(0., current.top() + point.y() - origin.y()))
            updated = QRectF(left, top, current.width(), current.height())
        else:
            updated = QRectF(handle if mode == "resize" else origin, point).normalized()
        self.overlays[self.active_region].setRect(updated)
        self.overlays[self.active_region].setVisible(True)
        self.changed = True

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan_start = None
            return
        if self.drag is None:
            return super().mouseReleaseEvent(event)
        if self.changed:
            box = self.overlays[self.active_region].rect()
            bound = self.sceneRect()
            if min(box.width(), box.height()) >= 1:
                self.boxes[self.active_region] = (box.left()/bound.width(), box.top()/bound.height(),
                                                  box.right()/bound.width(), box.bottom()/bound.height())
        self.drag = None
        self.redraw()
        self.region_changed.emit()


class MarkPolicyDialog(QDialog):
    def __init__(self, parent, product, policy):
        super().__init__(parent)
        self.setWindowTitle(f"레이저 마킹 검사 영역 및 기준 · {product}")
        self.resize(900, 730)
        self.product = product
        self.policy = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.enabled = QCheckBox("레이저 마킹 검사 사용")
        self.enabled.setChecked(policy.enabled)
        self.enabled.setEnabled(product.strip().casefold() != "qs1")
        self.conf = decimal(.001, .999, policy.confidence, 3)
        self.floor = decimal(.001, .999, max(.001, policy.review_floor), 3)
        self.uncertain = combo([("수동 검토 (REVIEW)", "REVIEW"), ("불량 (NG)", "NG")])
        self.uncertain.setCurrentIndex(self.uncertain.findData(policy.uncertain))
        self.orientation = combo([(title, key) for key, title in MARK_ORIENTATIONS.items()])
        self.orientation.setCurrentIndex(self.orientation.findData(policy.orientation))
        self.ocr = QLineEdit(policy.ocr_path)
        self.ocr.setPlaceholderText("기본 꺼짐 · 사용 시 Tesseract 실행 파일 경로")
        self.text = QLineEdit(", ".join(policy.ocr_texts))
        self.text.setPlaceholderText("OCR 사용 시 쉼표로 구분한 허용 문자열")
        for title, widget in (("제품 옵션", self.enabled), ("마킹 방향", self.orientation),
                              ("마킹 검출 신뢰도", self.conf),
                              ("불확실 구간 하한", self.floor), ("불확실 판정", self.uncertain),
                              ("정확한 OCR 검사 (선택)", self.ocr), ("OCR 허용 문자 (선택)", self.text)):
            form.addRow(title, widget)
        layout.addLayout(form)
        self.view = RegionView(self, policy)
        selection = QHBoxLayout()
        region = combo([("마킹 검사 영역 (파랑)", 0), ("마킹 허용 위치 (노랑)", 1)])
        region.currentIndexChanged.connect(lambda: setattr(self.view, "active_region", region.currentData()))
        selection.addWidget(region)
        selection.addLayout(buttons(("검증용 이미지 열기", self.choose_image),
                                    ("방향에 맞는 영역 예시", self.set_direction_example),
                                    ("전체 영역", lambda: self.set_region(0, (0., 0., 1., 1.))),
                                    ("위치 제한 해제", lambda: self.set_region(1, None))))
        layout.addLayout(selection)
        self.orientation_hint = note("")
        self.orientation.currentIndexChanged.connect(self.update_orientation_hint)
        self.update_orientation_hint()
        layout.addWidget(self.orientation_hint)
        layout.addWidget(note("안쪽을 끌면 이동합니다. 모서리를 끌면 크기를 바꿉니다. Shift를 누른 채 끌면 새 영역을 그립니다."))
        layout.addWidget(self.view, 1)
        actions = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Save).setText("저장")
        actions.button(QDialogButtonBox.Cancel).setText("취소")
        actions.accepted.connect(self.save)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "마킹 영역 설정용 이미지", "", IMAGE_FILTER)
        if path:
            self.parent().safe(self.view.open_image, path)

    def set_region(self, index, bounds):
        self.view.boxes[index] = bounds
        self.view.redraw()

    def update_orientation_hint(self):
        direction = self.orientation.currentData()
        guide = {"vertical": "표시된 마킹 전체를 세로로 긴 상자 하나에 담습니다.",
                 "horizontal": "표시된 마킹 전체를 가로로 긴 상자 하나에 담습니다.",
                 "auto": "표시된 마킹 전체를 상자 하나에 담습니다. OCR은 검출 상자의 방향을 따릅니다."}
        self.orientation_hint.setText(guide[direction] + " 영역 예시는 실제 마킹 위치에 맞게 옮겨 주세요.")

    def set_direction_example(self):
        scene = self.view.sceneRect()
        width, height = (scene.width(), scene.height()) if not scene.isEmpty() else (1, 1)
        direction = self.orientation.currentData()
        vertical = direction == "vertical" or (direction == "auto" and self.product.strip().casefold() == "qs1")
        if vertical:
            w, h = min(.32, .35 * height / width), .70
        else:
            w, h = .70, min(.32, .35 * width / height)
        self.set_region(0, ((1-w)/2, (1-h)/2, (1+w)/2, (1+h)/2))

    def save(self):
        try:
            policy = MarkPolicy(roi=self.view.boxes[0], confidence=self.conf.value(), review_floor=self.floor.value(),
                                uncertain=self.uncertain.currentData(), valid_region=self.view.boxes[1],
                                enabled=self.enabled.isChecked(), ocr_path=self.ocr.text().strip(),
                                ocr_texts=tuple(filter(None, (part.strip() for part in self.text.text().split(",")))),
                                orientation=self.orientation.currentData())
            policy.validate(self.product)
        except ValueError as exc:
            QMessageBox.warning(self, "마킹 검사 설정 확인", str(exc))
            return
        self.policy = policy
        self.accept()


class MarkingPages:
    def mark_product(self):
        value = self.mark_product_field.text().strip()
        if not value:
            raise StudioError("마킹 학습 탭에 제품 모델을 입력해 주세요.")
        return value

    def draft_key(self, field, product):
        return "marking_draft:" + field + ":" + product.casefold()

    def mark_policy(self, product):
        return configured_mark_policy(self.catalog, product) or MarkPolicy.from_config({}, product)

    def marking_training_tab(self):
        panel = QWidget()
        form = QFormLayout(panel)
        self.mark_product_field = QLineEdit(self.catalog.setting("marking_product", "QS1"))
        self.mark_data = note("")
        self.mark_view_rois = QCheckBox("촬영별로 적용한 마킹 ROI 사용")
        self.mark_roi_recipe = QComboBox()
        self.mark_scope = ScopeControl(self, self.catalog, task="marking")
        self.mark_roi_recipe.setEnabled(False)
        self.mark_view_rois.toggled.connect(self.mark_roi_recipe.setEnabled)
        self.mark_product_field.editingFinished.connect(lambda: self.safe(self.show_mark_data))
        form.addRow("제품 모델", self.mark_product_field)
        form.addRow("마킹 데이터셋", self.mark_data)
        form.addRow(self.mark_view_rois)
        form.addRow("ROI 레시피 버전", self.mark_roi_recipe)
        form.addRow("학습 이미지 범위", self.mark_scope)
        form.addRow(buttons(("마킹 검사 영역 및 기준", lambda: self.safe(self.edit_mark_policy))))
        self.show_mark_data()
        return panel

    def marking_plan_options(self):
        product = self.mark_product()
        ratios = [field.value() for field in self.ratios]
        use_rois = self.mark_view_rois.isChecked()
        recipe_id = self.mark_roi_recipe.currentData() if use_rois else None
        if use_rois and not recipe_id and self.train_ui_mode.currentData() == "simple":
            raise StudioError("촬영별 마킹 ROI를 사용하려면 승인된 레시피를 선택해 주세요.")
        self.validate_training_recipe(recipe_id)
        return (product, self.mark_policy(product), ratios, self.seed.value()), {
            "use_rois": use_rois, "recipe_id": recipe_id, **self.mark_scope.options()}

    def check_mark_preparation(self):
        args, options = self.marking_plan_options()
        self.start_background("마킹 라벨과 분할을 확인하는 중",
                              lambda: marking_plan(self.catalog, *args, **options)[0],
                              lambda report: self.display_preparation({"preparation": report}))

    def show_mark_data(self):
        product = self.mark_product()
        data = self.catalog.setting(self.draft_key("dataset", product), "")
        self.mark_data.setText(Path(data).name if data else "이 제품의 마킹 데이터셋을 준비해 주세요.")

    def edit_mark_policy(self):
        product = self.mark_product()
        dialog = MarkPolicyDialog(self, product, self.mark_policy(product))
        if dialog.exec():
            self.catalog.set(mark_policy_key(product), dialog.policy.config())
            self.catalog.set("marking_product", product)
            self.statusBar().showMessage("마킹 검사 영역과 판정 기준을 저장했습니다.", 6000)
            self.images_changed()

    def prepare_mark_data(self, after=None):
        args, options = self.marking_plan_options()
        product = args[0]

        def done(path):
            self.catalog.set(self.draft_key("dataset", product), str(path))
            self.catalog.set("marking_product", product)
            self.show_mark_data()
            if after:
                after(path)
                return
            manifest = read_json(path / "manifest.json")
            counts = manifest["counts"]
            self.show_report("마킹 데이터셋 준비", f"학습 {counts['train']}장 · 검증 {counts['val']}장 · 독립 시험 {counts['test']}장",
                             [f"{row['name']} · {row['reason']}"
                              for row in manifest["excluded"] + manifest.get("roi_projection", [])])

        def apply(report):
            if self.confirm_dataset_report(report):
                self.start_background("마킹 데이터셋을 저장하는 중",
                                      lambda: build_mark_dataset(self.catalog, *args,
                                                                 expected_plan=report["plan_id"], **options), done)

        self.start_background("마킹 라벨과 분할을 확인하는 중",
                              lambda: marking_plan(self.catalog, *args, **options)[0], apply)

    def train_mark(self):
        if self.worker.folder is not None:
            raise StudioError("다른 작업이 실행 중입니다.")
        self.prepare_mark_data(after=self.start_mark_snapshot)

    def start_mark_snapshot(self, path):
        product = self.mark_product()
        dataset = Path(path)
        manifest = read_json(dataset / "manifest.json")
        policy = self.mark_policy(product)
        if (not manifest.get("view_rois") and manifest["roi"] != list(policy.roi)) or not policy.enabled:
            raise StudioError("현재 활성 마킹 ROI로 데이터셋을 다시 준비해 주세요.")
        header, details = self.preparation_report(manifest)
        from .ui_training_scope import preview_dataset
        opts = self.training_options(str(dataset))
        recipe = manifest.get("roi_recipe")
        recipe_text = (f"\nROI · {recipe['product']} · {recipe.get('name', '검사 영역')} · 버전 {recipe.get('version', '미지정')}"
                       if recipe else f"\n마킹 ROI · {manifest['roi']}")
        if not preview_dataset(self, header + self.resolved_training_text(opts) + recipe_text, details,
                               apply=True, action="이 설정으로 마킹 학습 시작"):
            return
        opts.update(name=opts["name"] or f"{product} 레이저 마킹", kind="marking", catalog=str(self.catalog.root))
        self.start_job("train", directory=self.output_dir(), options=opts)

    def mark_verification_actions(self):
        self.page.addLayout(buttons(("마킹 검증", lambda: self.safe(self.start_mark_verification, "val")),
                                    ("마킹 기준 고정 및 독립 시험", lambda: self.safe(self.start_mark_verification, "test")),
                                    ("저장된 마킹 평가", lambda: self.safe(self.saved_mark_report)),
                                    ("운영 레시피 이미지 검사", lambda: self.safe(self.simulate_recipe))))

    def pick_mark_model(self, title, kind, *, approved=False, optional=False, unapproved=False):
        rows = [row for row in self.catalog.models() if row["kind"] == kind
                and (not approved or row["approved"]) and (not unapproved or not row["approved"])]
        entries = [f"{row['name']} · {row['id']}" for row in rows]
        if optional:
            entries.insert(0, "선택 안 함")
        if not entries:
            raise StudioError("조건에 맞는 등록 모델이 없습니다.")
        text, ok = QInputDialog.getItem(self, title, "모델 버전", entries, 0, False)
        if not ok:
            return False
        index = entries.index(text) - int(optional)
        return rows[index]["id"] if index >= 0 else None

    def start_mark_verification(self, split):
        model = self.pick_mark_model("마킹 모델 선택", "marking", unapproved=True)
        if not model:
            return
        kwargs = {"catalog": str(self.catalog.root), "model_id": model, "split": split}
        if split == "val":
            params = json.loads(self.catalog.model(model)["parameters"])
            manifest = read_json(Path(params["dataset"]) / "manifest.json")
            product = manifest["product"]
            draft = self.mark_policy(product)
            if list(draft.roi) != manifest["roi"]:
                draft = replace(draft, roi=manifest["roi"], valid_region=None, enabled=True)
            dialog = MarkPolicyDialog(self, product, draft)
            if not dialog.exec():
                return
            if not manifest.get("view_rois"):
                self.catalog.set(mark_policy_key(product), dialog.policy.config())
            appearance = self.pick_mark_model("최종 제품 지표에 사용할 외관 모델", "appearance", approved=True,
                                              optional=True)
            if appearance is False:
                return
            recall, ok = QInputDialog.getDouble(self, "마킹 검출 기준", "승인 최소 재현율 (%)", 95, 1, 100, 1)
            if not ok:
                return
            kwargs.update(policy=dialog.policy.config(), minimum_recall=recall / 100, appearance=appearance)
        elif not confirm(self, "마킹 독립 시험", "저장된 마킹 검증 기준을 고정하고 독립 시험을 실행할까요?"):
            return
        self.start_job("mark_evaluate", **kwargs)

    def saved_mark_report(self):
        model = self.pick_mark_model("저장된 마킹 평가 모델 선택", "marking")
        if not model:
            return
        row = self.catalog.model(model)
        report = json.loads(row["test"]) or json.loads(row["validation"])
        if not report.get("images"):
            raise StudioError("저장된 마킹 검증 또는 독립 시험이 없습니다.")
        self.show_mark_report(report)

    def show_mark_report(self, report):
        metrics = report["metrics"]
        labels = {"detection_recall": "마킹 검출 재현율", "missing_escape_rate": "누락 제품 미검률",
                  "false_missing_reject_rate": "정상 마킹 과검률", "false_detection_rate": "마킹 오검출률",
                  "review_rate": "수동 검토율", "error_rate": "오류율"}
        rate = lambda value: "—" if value is None else f"{value:.2%}"
        lines = [f"{title} {rate(metrics[key])}" for key, title in labels.items()]
        lines.append(f"장당 처리 시간 {self.format_cell(metrics['mean_ms'])} ms · P95 {self.format_cell(metrics['p95_ms'])} ms")
        lines.extend(f"{case['name']} {case['count']}장" + (" · " + ", ".join(
            f"{key} {value}" for key, value in case["statuses"].items()) if case["count"] else "")
                     for case in report["cases"].values())
        if report.get("final"):
            final = report["final"]
            counts = final["handled"]["matrix"]
            outcomes = " · ".join(f"{state} {sum(group[state] for group in counts.values())}개"
                               for state in ("OK", "NG", "REVIEW", "ERROR"))
            lines.append(f"최종 제품 {final['units']}개 · 미검률 {rate(final['handled']['escape_rate'])} · "
                         f"과검률 {rate(final['handled']['false_reject_rate'])}")
            lines.append(outcomes)
        state = "독립 시험 · 승인 기준 충족" if report["qualified"] else (
            "독립 시험 · 승인 기준 미충족" if report["split"] == "test" else "검증 · ONNX 판정 일치"
            if report["rule_parity"] else "검증 · ONNX 판정 불일치")
        self.show_mark_samples(state, report["images"], lines)

    def show_mark_samples(self, title, rows, lines=()):
        from .ui_models import DetectionPreview

        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(1120, 680)
        layout = QVBoxLayout(dialog)
        if lines:
            layout.addWidget(note("   |   ".join(lines)))
        split = QSplitter()
        items, preview = QListWidget(), DetectionPreview()
        split.addWidget(items)
        split.addWidget(preview)
        split.setStretchFactor(1, 3)
        layout.addWidget(split, 1)
        status = note("")
        layout.addWidget(status)

        def show(item, _previous):
            if not item:
                return
            row = item.data(Qt.UserRole)
            combined = row.get("final")
            appearance = combined["appearance"] if combined else {}
            detected = [{**hit, "kind": "unverified"} for hit in appearance.get("detections", [])]
            detected.extend({**hit, "kind": "mark" if hit["valid"] else "mark_out"} for hit in row["detections"])
            truth = row.get("truth", [])
            missed = [0] if truth and row.get("expected_mark") and not row.get("localized") else []
            self.safe(preview.load, {**row, "detections": detected, "missed": missed, "truth": truth})
            text = f"외관 검사 {appearance.get('status', '미실행')} · 마킹 검사 {row['status']} · "
            text += f"최종 판정 {combined['status'] if combined else '미실행'}"
            if row.get("confidence") is not None:
                text += f" · 마킹 검출 신뢰도 {row['confidence']:.3f}"
            if row.get("orientation"):
                text += f" · 마킹 방향 {MARK_ORIENTATIONS[row['orientation']]}"
            reasons = combined["reasons"] if combined else row.get("reasons", [])
            status.setText(text + ("\n" + " · ".join(reasons) if reasons else ""))
            code = combined["status"] if combined else row["status"]
            status.setStyleSheet("font-weight: bold; color: " + {
                "OK": "#69f3cf", "NG": "#ff8c81", "REVIEW": "#ffc668", "ERROR": "#ff8c81"}[code])

        items.currentItemChanged.connect(show)
        for row in rows:
            final = row.get("final")
            prefix = f"최종 {final['status']} · 마킹" if final else "마킹"
            item = QListWidgetItem(f"{prefix} {row['status']} · {row['name']}")
            item.setData(Qt.UserRole, row)
            items.addItem(item)
        if rows:
            items.setCurrentRow(0)
        dialog.exec()

    def recipe_actions(self):
        self.page.addLayout(buttons(("운영 레시피 버전 저장", lambda: self.safe(self.new_recipe)),
                                    ("운영 레시피 활성화 / 롤백", lambda: self.safe(self.use_recipe)),
                                    ("운영 레시피 배포 복사", lambda: self.safe(self.copy_recipe))))

    def choose_recipe_product(self):
        current = self.mark_product_field.text().strip() or "QS1"
        products = sorted({"QS1", current, *self.catalog.product_models()}, key=str.casefold)
        if len(products) == 1:
            return products[0]
        product, ok = QInputDialog.getItem(self, "운영 레시피 제품 선택", "제품 모델", products,
                                          products.index(current), False)
        return product if ok else None

    def new_recipe(self):
        product = self.choose_recipe_product()
        if not product:
            return
        enabled = self.mark_policy(product).enabled
        appearance = self.pick_mark_model("운영 레시피 외관 모델 선택", "appearance", approved=True)
        if not appearance:
            return
        marking = self.pick_mark_model("마킹 모델 선택", "marking", approved=True) if enabled else None
        if enabled and not marking:
            return
        identifier = save_recipe(self.catalog, product, appearance, marking, enabled=enabled)
        self.show_report("운영 레시피 저장", f"{product} · {identifier}", ["운영 레시피 활성화에서 사용할 버전을 선택합니다."])

    def select_recipe(self):
        product = self.choose_recipe_product()
        if not product:
            return None
        rows = recipes(self.catalog, product)
        if not rows:
            raise StudioError("이 제품의 승인된 운영 레시피 버전이 없습니다.")
        active = self.catalog.setting(recipe_key(product))
        labels = [f"{row['id']} · {row['created'][:19]} · "
                  f"{'운영 중' if row['id'] == active else '저장됨'}" for row in rows]
        picked, ok = QInputDialog.getItem(self, "운영 레시피 버전 선택", product, labels, 0, False)
        return rows[labels.index(picked)]["id"] if ok else None

    def use_recipe(self):
        identifier = self.select_recipe()
        if identifier and confirm(self, "운영 레시피 전환", f"{identifier} 버전을 활성 레시피로 지정할까요?"):
            activate_recipe(self.catalog, identifier)
            self.statusBar().showMessage(f"운영 레시피 활성화 · {identifier}", 9000)

    def copy_recipe(self):
        identifier = self.select_recipe()
        if identifier:
            target = QFileDialog.getExistingDirectory(self, "운영 배포 폴더")
            if target:
                reveal(export_recipe(self.catalog, identifier, target))

    def simulate_recipe(self):
        product = self.choose_recipe_product()
        if not product:
            return
        selected, _ = QFileDialog.getOpenFileNames(self, "운영 레시피 검사 이미지", "", IMAGE_FILTER)
        if not selected:
            return

        def action():
            inspector = QS1Inspector(self.catalog.root, recipe=product)
            rows = []
            for path in selected:
                result = inspector.simulate(path)
                rows.append({**result["marking"], "path": path, "name": Path(path).name, "final": result})
            return rows

        self.start_background("운영 레시피로 이미지를 검사하는 중", action,
                              lambda rows: self.show_mark_samples("레이저 마킹 및 최종 판정", rows))
