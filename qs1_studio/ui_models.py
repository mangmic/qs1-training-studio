"""Verification, review and model release pages."""
import json
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QLineEdit,
                               QListWidget, QListWidgetItem, QSplitter, QTableWidget, QVBoxLayout, QWidget)

from .core import StudioError, image_load, read_json
from .inspection import Rules, activate, approve, evidence, export_bundle
from .jobs import plan_model
from .marking_eval import marking_evidence
from .ui_data import IMAGE_FILTER, combo, note, reveal
from .ui_support import buttons, confirm
from .ui_training import decimal, metrics_text

STATES = {"tp": ("정탐", "#52e2aa"), "fp": ("오탐", "#ff8168"), "low": ("낮은 신뢰도", "#ffd082"),
          "unverified": ("예측", "#52d3ec"), "fn": ("미검출", "#d4a0ff"),
          "mark": ("마킹 검출", "#ffd277"), "mark_out": ("허용 위치 밖", "#ff8168")}


class DetectionPreview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 220)
        self.image = QImage()
        self.result = {}

    def load(self, result):
        self.result = result
        self.image = QImage()
        if result and result["status"] != "ERROR":
            image = image_load(result["path"])
            h, w = image.shape[:2]
            self.image = QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#192536"))
        if self.image.isNull():
            painter.setPen(QColor("#b8c8db"))
            painter.drawText(self.rect(), Qt.AlignCenter, "표시할 검사 이미지가 없습니다.")
            return
        gain = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * gain, self.image.height() * gain
        left, top = (self.width() - w) / 2, (self.height() - h) / 2
        painter.drawImage(QRectF(left, top, w, h), self.image)

        def rect(box):
            x1, y1, x2, y2 = box
            return QRectF(left + x1 * gain, top + y1 * gain, (x2 - x1) * gain, (y2 - y1) * gain)

        if self.result.get("roi"):
            painter.setPen(QPen(QColor("#eff6ff"), 1, Qt.DashLine))
            painter.drawRect(rect(self.result["roi"]))
        if self.result.get("valid_region"):
            painter.setPen(QPen(QColor("#ffd277"), 1, Qt.DashLine))
            painter.drawRect(rect(self.result["valid_region"]))
        overlays = [*self.result["detections"], *({**self.result["truth"][j], "kind": "fn"}
                                                  for j in self.result["missed"])]
        for row in overlays:
            label, color = STATES[row["kind"]]
            box = rect(row["box"])
            painter.setPen(QPen(QColor(color), 2))
            painter.drawRect(box)
            text = f"{label} · {row['name']}" + (f" · {row['score']:.2f}" if "score" in row else "")
            x = max(int(left), int(box.left()))
            y = max(int(top), int(box.top()) - 19)
            painter.fillRect(x, y, min(self.width() - x, painter.fontMetrics().horizontalAdvance(text) + 8), 19,
                             QColor("#101925"))
            painter.drawText(x + 4, y + 14, text)


class ModelPages:
    def verify_page(self):
        self.on_page("모델 검증", "시험 이미지에서 감지 상자와 제품 단위 OK/NG를 확인합니다.")
        form = QFormLayout()
        self.verify_model = QComboBox()
        self.verify_model.currentIndexChanged.connect(lambda: self.safe(self.restore_rules))
        self.verify_engine = combo([("PyTorch (확인용)", "torch"), ("ONNX Runtime (운영 방식)", "onnx")])
        self.verify_conf = decimal(0.001, 0.999, 0.25, 3)
        self.verify_conf.setSingleStep(0.025)
        self.rule_reject, self.rule_required, self.roi = QLineEdit(), QLineEdit(), QLineEdit()
        self.rule_reject.setPlaceholderText("불량 클래스 이름, 쉼표로 구분")
        self.rule_required.setPlaceholderText("예: 나사=2, 커넥터=1")
        self.roi.setPlaceholderText("예: 0.1, 0.1, 0.9, 0.9 · 비우면 전체 이미지")
        for name, control in (("모델", self.verify_model), ("추론 방식", self.verify_engine), ("신뢰도", self.verify_conf),
                              ("검출 시 NG", self.rule_reject), ("부족 시 NG", self.rule_required),
                              ("ROI 좌상단·우하단 (0~1)", self.roi)):
            form.addRow(name, control)
        self.page.addLayout(form)
        self.rule_hint = note("")
        self.page.addWidget(self.rule_hint)
        self.page.addLayout(buttons(("독립 시험 세트 검증", lambda: self.safe(self.verify_selected, True)),
                                    ("이미지 선택 및 시뮬레이션", lambda: self.safe(self.verify_selected, False)),
                                    ("저장된 검증 결과", lambda: self.safe(self.load_saved_report))))
        self.mark_verification_actions()
        self.verify_summary = note("아직 검증한 결과가 없습니다.")
        self.page.addWidget(self.verify_summary)
        self.detection_filter = combo([("모든 결과", "all"),
                                      *((STATES[code][0], code) for code in ("tp", "fp", "low", "fn")),
                                      ("처리 오류", "ERROR")])
        self.detection_filter.currentIndexChanged.connect(self.filter_detections)
        self.page.addWidget(self.detection_filter)
        panel = QSplitter()
        self.verify_items = QListWidget()
        self.verify_items.currentItemChanged.connect(lambda item, previous: self.safe(self.display_verification, item))
        preview = QWidget()
        preview_column = QVBoxLayout(preview)
        self.detection_preview = DetectionPreview()
        self.detection_details = note("")
        preview_column.addWidget(self.detection_preview, 1)
        preview_column.addWidget(self.detection_details)
        panel.addWidget(self.verify_items)
        panel.addWidget(preview)
        panel.setStretchFactor(1, 3)
        self.page.addWidget(panel, 1)
        self.verification_rows = []

    def restore_rules(self):
        selected = self.verify_model.currentData()
        if not selected:
            self.rule_hint.setText("먼저 학습 모델을 저장하거나 모델 관리에서 가져오세요.")
            return
        model = self.catalog.model(selected)
        previous = json.loads(model["test"]).get("rules") or {}
        self.rule_reject.setText(", ".join(previous.get("reject", [])))
        self.rule_required.setText(", ".join(f"{key}={count}" for key, count in previous.get("required", {}).items()))
        self.roi.setText(", ".join(map(str, previous.get("roi") or [])))
        self.verify_conf.setValue(previous.get("confidence", 0.25))
        model_plan = json.loads(model["parameters"])
        classes = json.loads(model["export"]).get("classes", [])
        if not classes and model_plan.get("dataset"):
            classes = read_json(Path(model_plan["dataset"]) / "data.yaml")["names"]
        self.rule_hint.setText("모델 클래스 · " + (", ".join(classes) or "모델 학습 시 사용한 클래스 이름을 입력하세요."))

    def verify_selected(self, heldout):
        model_id = self.verify_model.currentData()
        if not model_id:
            raise StudioError("검증할 모델을 선택해 주세요.")
        reject = [part.strip() for part in self.rule_reject.text().split(",") if part.strip()]
        try:
            required = {}
            for part in filter(str.strip, self.rule_required.text().split(",")):
                name, count = part.split("=", 1)
                if name.strip() in required:
                    raise ValueError
                required[name.strip()] = int(count)
            roi = [float(x.strip()) for x in self.roi.text().split(",")] if self.roi.text().strip() else None
            Rules(reject, required, self.verify_conf.value(), roi).pixels(1000, 1000)
        except (ValueError, TypeError) as exc:
            raise StudioError("필수 개체 수량 또는 ROI 좌표를 확인해 주세요.") from exc
        files = []
        if not heldout:
            files, _ = QFileDialog.getOpenFileNames(self, "시험 이미지 선택", "", IMAGE_FILTER)
            if not files:
                return
        record = self.catalog.model(model_id)
        provider = self.verify_engine.currentData()
        prior = json.loads(record["test"])
        self.start_job("evaluate", model=plan_model(self.catalog, model_id), provider=provider, files=files,
                       rules={"reject": reject, "required": required, "confidence": self.verify_conf.value(), "roi": roi},
                       object_metrics=heldout,
                       save_evidence=heldout and not record["approved"] and
                       (provider == "onnx" or not prior.get("qualified") or prior.get("provider") != "onnx"))

    def load_saved_report(self):
        selected = self.verify_model.currentData()
        if not selected:
            raise StudioError("모델을 선택해 주세요.")
        report = json.loads(self.catalog.model(selected)["test"])
        if not report.get("report"):
            raise StudioError("저장된 독립 시험 결과가 없습니다.")
        self.show_verification(report)

    def show_verification(self, result):
        summary = result["summary"]
        prefix = "독립 시험" if result["heldout"] else "시뮬레이션"
        if not result["qualified"]:
            prefix += " · 제품 판정 평가 미완료"
        rate = lambda value: "—" if value is None else f"{value:.2%}"
        self.verify_summary.setText(f"{prefix}   ·   제품 {summary['total']}개   ·   정분류 {summary['correct']}개"
                                    f"   ·   과검 {summary['false_reject']}개 ({rate(summary['false_reject_rate'])})"
                                    f"   ·   미검 {summary['escape']}개 ({rate(summary['escape_rate'])})"
                                    f"   ·   미확인 {summary['unknown']}개   ·   오류 {summary['errors']}개"
                                    f"   ·   장당 {self.format_cell(summary['average_ms'])} ms")
        self.verification_rows = read_json(result["report"])["images"]
        self.filter_detections()

    def filter_detections(self):
        mode = self.detection_filter.currentData()
        self.verify_items.clear()
        for row in self.verification_rows:
            kinds = {box["kind"] for box in row.get("detections", [])} | {row["status"]}
            if row.get("missed"):
                kinds.add("fn")
            if mode != "all" and mode not in kinds:
                continue
            item = QListWidgetItem(f"{row['status']} · {row['name']}")
            item.setData(Qt.UserRole, row)
            self.verify_items.addItem(item)
        if self.verify_items.count():
            self.verify_items.setCurrentRow(0)
        else:
            self.display_verification(None)

    def display_verification(self, item):
        row = item.data(Qt.UserRole) if item else {}
        self.detection_preview.load(row)
        if row:
            quality = {"good": "양품", "bad": "불량", "unknown": "미확인"}[row["category"]]
            found = sorted({box["name"] for box in row.get("detections", [])})
            text = f"정답 {quality} · 예측 {row['status']} · 검출 클래스 {', '.join(found) or '없음'}"
            if row["reasons"]:
                text += "\n" + " · ".join(row["reasons"])
        else:
            text = ""
        self.detection_details.setText(text)

    def model_page(self):
        self.on_page("모델 관리", "모델 버전을 비교하고, 독립 시험과 ONNX 대조를 마친 모델을 운영 대상으로 지정합니다.")
        self.model_table = QTableWidget()
        self.setup_table(self.model_table, ["이름", "버전 ID", "모델", "데이터셋", "검증 mAP50–95", "시험", "ONNX", "상태", "검사 유형"])
        self.model_table.setToolTip("여러 버전을 선택하여 상세 비교할 수 있습니다.")
        self.page.addWidget(self.model_table, 1)
        self.page.addLayout(buttons(("모델 가져오기", lambda: self.safe(self.import_weights)),
                                    ("상세 비교", lambda: self.safe(self.compare_models)),
                                    ("ONNX 내보내기 및 대조", lambda: self.safe(self.export_model)),
                                    ("ONNX 폴더 열기", lambda: self.safe(self.open_export))))
        self.page.addLayout(buttons(("모델 승인", lambda: self.safe(self.approve_model)),
                                    ("외관 모의 검사 모델 변경", lambda: self.safe(self.activate_model)),
                                    ("외관 단독 ONNX 복사", lambda: self.safe(self.copy_deployment)),
                                    ("등록 삭제", lambda: self.safe(self.delete_model))))
        self.recipe_actions()
        self.page.addLayout(buttons(("촬영별 검사 레시피 내보내기", lambda: self.safe(self.export_view_layout)),
                                    ("비교 검출기 모델 등록", lambda: self.safe(self.register_view_detector))))

    def refresh_models(self, select=None):
        active = self.catalog.setting("production")
        preserved = self.verify_model.currentData()
        self.verify_model.blockSignals(True)
        self.verify_model.clear()
        self.model_table.setRowCount(0)
        for i, model in enumerate(self.catalog.models()):
            status = "외관 모의 검사" if model["id"] == active else ("승인" if model["approved"] else "검토 대기")
            tested, exported = json.loads(model["test"]), json.loads(model["export"])
            validation = json.loads(model["validation"])
            metric = validation.get("training_metrics", validation).get("map")
            self.put_row(self.model_table, i, [model["name"], model["id"], model["arch"], model["version"] or "미지정",
                                               "—" if metric is None else f"{metric:.2%}",
                                               "완료" if tested.get("qualified") else ("미완료" if tested else "미실행"),
                                               "통과" if exported.get("passed") else ("불일치" if exported else "미실행"),
                                               status, "레이저 마킹" if model["kind"] == "marking" else "외관"])
            if model["kind"] == "appearance":
                self.verify_model.addItem(f"{model['name']} · {model['id']}", model["id"])
            if model["id"] == select:
                self.model_table.selectRow(i)
        index = self.verify_model.findData(select or preserved)
        if index >= 0:
            self.verify_model.setCurrentIndex(index)
        self.verify_model.blockSignals(False)
        self.safe(self.restore_rules)
        self.refresh_dashboard()
        self.refresh_comparison_marking()

    def selected_models(self):
        models = [self.model_table.item(index.row(), 1).text() for index in self.model_table.selectionModel().selectedRows()]
        if not models:
            raise StudioError("모델 표에서 버전을 선택해 주세요.")
        return models

    def one_model(self):
        models = self.selected_models()
        if len(models) != 1:
            raise StudioError("모델 한 개를 선택해 주세요.")
        return models[0]

    def import_weights(self):
        source, _ = QFileDialog.getOpenFileName(self, "신뢰하는 YOLO26 모델 선택", "", "PyTorch 모델 (*.pt)")
        if source and confirm(self, "모델 가져오기", "이 .pt 파일을 신뢰하며 불러오시겠습니까?"):
            self.start_job("import", source=source)

    def export_model(self):
        model_id = self.one_model()
        model = self.catalog.model(model_id)
        if model["approved"]:
            raise StudioError("승인 모델의 ONNX 결과는 고정됩니다.")
        self.start_job("export", model=plan_model(self.catalog, model_id))

    def open_export(self):
        exported = json.loads(self.catalog.model(self.one_model())["export"])
        if not exported:
            raise StudioError("저장된 ONNX 결과가 없습니다.")
        reveal(Path(exported["path"]).parent)

    def compare_models(self):
        rows = []
        for model_id in self.selected_models():
            row = self.catalog.model(model_id)
            tested = json.loads(row["test"])
            summary = tested.get("summary", {})
            rows.append(f"{row['name']} · {row['id']} · {row['arch']} · {row['created']}\n"
                        f"데이터셋 {row['version'] or '미지정'}\n"
                        f"검증  {metrics_text(json.loads(row['validation']))}\n"
                        f"시험  {metrics_text(tested.get('object_metrics'))}\n"
                        f"제품 단위 과검 {self.format_cell(summary.get('false_reject'))} · "
                        f"미검 {self.format_cell(summary.get('escape'))} · "
                        f"제품 {self.format_cell(summary.get('total'))}\n"
                        f"가중치 {row['path']}")
        self.show_report("모델 비교", "버전별 학습·검증·시험 결과", rows)

    def approve_model(self):
        model_id = self.one_model()
        model = self.catalog.model(model_id)
        if model["kind"] == "marking":
            report, _ = marking_evidence(model)
            if confirm(self, "마킹 모델 승인", f"{model['name']} · 독립 시험 {report['metrics']['count']}장\n"
                       "이 마킹 모델 버전과 검사 기준을 승인할까요?"):
                approve(self.catalog, model_id)
                self.refresh_models(model_id)
            return
        report, _ = evidence(model)
        s = report["summary"]
        prompt = (f"{model['name']} · 양품 {s['good']}개, 불량 {s['bad']}개\n"
                  f"과검 {s['false_reject']}개 ({s['false_reject_rate']:.2%}), "
                  f"미검 {s['escape']}개 ({s['escape_rate']:.2%})\n이 결과와 검사 규칙을 검토하고 운영을 승인할까요?")
        if confirm(self, "운영 승인", prompt):
            approve(self.catalog, model_id)
            self.refresh_models(model_id)

    def activate_model(self):
        model_id = self.one_model()
        model = self.catalog.model(model_id)
        if confirm(self, "외관 모의 검사 모델 변경", f"{model['name']} · {model_id} 버전을 선택할까요?"):
            activate(self.catalog, model_id)
            self.refresh_models(model_id)

    def copy_deployment(self):
        model_id = self.one_model()
        selected = QFileDialog.getExistingDirectory(self, "배포 파일 대상 폴더")
        if selected:
            reveal(export_bundle(self.catalog, model_id, selected))

    def delete_model(self):
        model_id = self.one_model()
        if confirm(self, "모델 등록 삭제", "목록에서 이 버전을 삭제할까요? 보관된 학습·검증 파일은 유지됩니다."):
            self.catalog.remove_model(model_id)
            self.refresh_models()
