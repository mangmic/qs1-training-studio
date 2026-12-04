"""Korean controls and reports for comparison experiments."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QSplitter, QTableWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from .comparison_data import comparison_root, model_records, prepare_experiment, stage_name, stage_order
from .comparison_eval import variant_name, variants
from .comparison_metrics import STATES, Thresholds
from .core import StudioError, read_json
from .ui_data import combo, note, reveal
from .ui_models import DetectionPreview
from .ui_support import buttons, confirm
from .ui_training import decimal, spin

QUALITY = {"good": "양품", "bad": "불량"}
STATE_NAMES = {"OK": "통과", "NG": "불합격", "REVIEW": "수동 검토", "ERROR": "오류"}


def setup_options(control, items, selection=None):
    previous = control.blockSignals(True)
    control.clear()
    for label, value in items:
        control.addItem(label, value)
    index = control.findData(selection)
    if index >= 0:
        control.setCurrentIndex(index)
    control.blockSignals(previous)


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def ms(value):
    return "—" if value is None else f"{value:.2f}"


class ComparisonPages:
    def comparison_training_tab(self, tabs):
        panel = QWidget()
        content = QVBoxLayout(panel)
        form = QFormLayout()
        self.training_experiment = QComboBox()
        self.training_experiment.currentIndexChanged.connect(lambda: self.safe(self.show_training_stages))
        self.training_ratio = spin(0, 500, 100)
        self.comparison_batch = spin(1, 512, 8)
        self.cls_epochs = spin(1, 10000, 60)
        self.cls_batch = spin(1, 512, 8)
        self.cls_size = spin(32, 1024, 224, 32)
        self.cls_roi = QLineEdit()
        self.cls_roi.setPlaceholderText("예: 0.1, 0.1, 0.9, 0.9 · 비우면 전체 이미지")
        self.cls_weights = QLineEdit()
        self.cls_weights.setPlaceholderText("비우면 공식 분류 가중치를 사용")
        weights = QHBoxLayout()
        weights.addWidget(self.cls_weights, 1)
        weights.addLayout(buttons(("분류 가중치 선택", lambda: self.safe(self.pick_cls_weights))))
        for title, field in (("비교 실험", self.training_experiment), ("불량 대비 양품 비율 (%)", self.training_ratio),
                             ("검출 고정 배치", self.comparison_batch), ("분류 에폭", self.cls_epochs),
                             ("분류 고정 배치", self.cls_batch), ("분류 입력 크기", self.cls_size),
                             ("분류 검사 영역", self.cls_roi), ("초기 분류 가중치", weights)):
            form.addRow(title, field)
        content.addLayout(form)
        content.addWidget(note("새 실험에는 기본 설정 탭의 데이터셋·모델·검출 에폭·입력 크기·시드·장치를 적용합니다. "
                               "기존 실험은 저장된 설정으로 이어서 실행합니다."))
        self.stage_table = QTableWidget()
        self.setup_table(self.stage_table, ["학습 모델", "상태", "고유 불량 / 양품 이미지", "에폭당 이미지"])
        content.addWidget(self.stage_table, 1)
        tabs.addTab(panel, "비교 학습 설정")

    def pick_cls_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "신뢰하는 분류 초기 가중치 선택", "", "PyTorch 모델 (*.pt)")
        if path:
            self.cls_weights.setText(path)

    def comparison_training(self, mode, runtime=None):
        if self.worker.folder is not None:
            raise StudioError("다른 작업이 실행 중입니다.")
        experiment = self.training_experiment.currentData()
        ratio = self.training_ratio.value()
        if experiment:
            self.queue_comparison(experiment, mode, ratio)
            return
        master = self.train_data.currentData()
        if not master:
            raise StudioError("먼저 공통 데이터셋 버전을 생성해 주세요.")
        weights = self.weights.text().strip()
        cls_weights = self.cls_weights.text().strip()
        try:
            roi = [float(value) for value in self.cls_roi.text().split(",")] if self.cls_roi.text().strip() else None
        except ValueError as exc:
            raise StudioError("분류 검사 영역 좌표를 확인해 주세요.") from exc
        config = {"master": master, "arch": self.train_arch.currentData(), "epochs": self.epochs.value(),
                  "imgsz": self.size.value(), "batch": runtime["batch"] if runtime else self.comparison_batch.value(),
                  "device": runtime["device"] if runtime else self.device.currentData(),
                  "seed": self.seed.value(), "lr": self.lr.value(), "weights": str(Path(weights).resolve()) if weights else None,
                  "cls_weights": str(Path(cls_weights).resolve()) if cls_weights else None, "ratio": ratio, "roi": roi,
                  "cls_epochs": self.cls_epochs.value(), "cls_batch": self.cls_batch.value(), "cls_imgsz": self.cls_size.value()}
        if runtime:
            config["optimizer"] = runtime["optimizer"]
            if "augmentation" in runtime:
                config["augmentation"] = runtime["augmentation"]
        if mode == "C":
            raise StudioError("혼합 검출기를 학습한 기존 비교 실험을 선택해 주세요.")
        self.start_background("공통 데이터셋을 확인하는 중", lambda: prepare_experiment(self.catalog, config),
                              lambda path: self.queue_comparison(str(path), mode, ratio))

    def queue_comparison(self, experiment, mode, ratio):
        self.refresh_experiments(experiment)
        self.start_job("compare_train", directory=Path(experiment) / "training",
                       experiment=experiment, selection=mode, ratio=ratio)

    def show_training_stages(self, updates=None):
        self.stage_table.setRowCount(0)
        selected = self.training_experiment.currentData()
        if not selected:
            return
        root = Path(selected)
        config = read_json(root / "experiment.json")
        records = model_records(root)
        ordering = ["A", *[f"B-{ratio}" for ratio in config["ratios"] if ratio], "C"]
        for i, stage in enumerate(ordering):
            record = records.get(stage)
            counts = record["counts"] if record else {}
            state = "완료" if record else ("중단 또는 실패" if list((root / stage).glob("attempt-*")) else "대기")
            if updates and stage == updates.get("stage"):
                state = updates.get("stage_state") or f"{updates.get('epoch', 0)} / {updates.get('epochs', 0)} 에폭"
            self.put_row(self.stage_table, i, [stage_name(stage), state, f"{counts['defective_images']} / {counts['normal_images']}"
                                             if "defective_images" in counts else "—", counts.get("epoch_images", "—")])

    def comparison_page(self):
        self.on_page("AI 모델 비교 시험", "공통 검증 세트에서 기준을 조정하고, 고정한 설정으로 독립 시험을 실행합니다.")
        top = QHBoxLayout()
        form = QFormLayout()
        self.comparison_experiment = QComboBox()
        self.comparison_experiment.currentIndexChanged.connect(lambda: self.safe(self.comparison_selection))
        self.comparison_report = QComboBox()
        self.comparison_report.currentIndexChanged.connect(lambda: self.safe(self.load_comparison_report))
        self.comparison_primary = QComboBox()
        self.hybrid_detector = QComboBox()
        self.hybrid_detector.currentIndexChanged.connect(lambda: self.safe(self.refresh_primary))
        self.benchmark_device = combo([("CPU", "cpu"), ("NVIDIA GPU 0", "0")])
        self.comparison_mark = QComboBox()
        form.addRow("비교 실험", self.comparison_experiment)
        form.addRow("하이브리드 검출기", self.hybrid_detector)
        form.addRow("검증에서 우선 확인할 전략", self.comparison_primary)
        form.addRow("측정 장치", self.benchmark_device)
        form.addRow("공통 마킹 모델", self.comparison_mark)
        top.addLayout(form, 1)
        thresholds = QFormLayout()
        self.det_threshold = decimal(.01, .99, .25, 2)
        self.cls_good_threshold = decimal(0, .49, .35, 2)
        self.cls_bad_threshold = decimal(.51, 1, .65, 2)
        self.review_margin = decimal(0, .98, .05, 2)
        for title, field in (("검출 기준", self.det_threshold), ("분류 양품 상한", self.cls_good_threshold),
                             ("분류 불량 하한", self.cls_bad_threshold), ("검출 검토 폭", self.review_margin)):
            field.setSingleStep(.05)
            thresholds.addRow(title, field)
        top.addLayout(thresholds, 1)
        self.page.addLayout(top)
        action = buttons(("검증 세트 평가", lambda: self.safe(self.run_comparison_validation)),
                         ("검증 설정 고정 및 독립 시험", lambda: self.safe(self.run_comparison_test)),
                         ("보고서 폴더 열기", lambda: self.safe(self.open_comparison_report)))
        self.validation_button = action.itemAt(0).widget()
        self.test_button = action.itemAt(1).widget()
        self.page.addLayout(action)
        selection = QHBoxLayout()
        selection.addWidget(QLabel("보고서"))
        selection.addWidget(self.comparison_report, 1)
        self.result_basis = combo([("검토·오류 포함 (보류)", "handled"), ("자동 이진 판정", "raw")])
        self.result_basis.currentIndexChanged.connect(self.show_comparison_results)
        selection.addWidget(self.result_basis)
        self.page.addLayout(selection)
        self.comparison_note = note("")
        self.page.addWidget(self.comparison_note)
        tabs = QTabWidget()
        self.page.addWidget(tabs, 1)
        self.metrics_table = QTableWidget()
        self.setup_table(self.metrics_table, ["전략", "양품", "불량", "정탐", "과검", "정상 통과", "미검", "미검률",
                                             "과검률", "불량 재현율", "정밀도", "검토율", "오류율", "평균 (ms)",
                                             "P95 (ms)", "이진 평가 범위"])
        tabs.addTab(self.metrics_table, "제품 지표 및 시간")
        detail = QWidget()
        col = QVBoxLayout(detail)
        filters = QHBoxLayout()
        self.detail_variant = QComboBox()
        self.detail_variant.currentIndexChanged.connect(self.show_comparison_detail)
        self.error_filter = combo([("모든 이미지", "all"), ("미검 제품", "fn"), ("과검 제품", "fp"),
                                   ("모델 불일치", "disagreement"), ("수동 검토", "REVIEW"), ("처리 오류", "ERROR")])
        self.error_filter.currentIndexChanged.connect(self.show_comparison_detail)
        filters.addWidget(self.detail_variant, 1)
        filters.addWidget(self.error_filter)
        col.addLayout(filters)
        self.matrix_label = note("")
        col.addWidget(self.matrix_label)
        gallery = QSplitter()
        self.error_gallery = QListWidget()
        self.error_gallery.currentItemChanged.connect(lambda item, _: self.safe(self.show_comparison_image, item))
        gallery.addWidget(self.error_gallery)
        self.comparison_preview = DetectionPreview()
        gallery.addWidget(self.comparison_preview)
        gallery.setStretchFactor(1, 3)
        col.addWidget(gallery, 1)
        self.sample_detail = note("")
        col.addWidget(self.sample_detail)
        tabs.addTab(detail, "혼동 행렬 및 오류 이미지")
        self.threshold_sweep = QTableWidget()
        self.setup_table(self.threshold_sweep, ["전략", "검출 기준", "미검률", "과검률", "검토율", "오류율"])
        tabs.addTab(self.threshold_sweep, "검증 기준값 비교")
        self.comparison_result = None

    def refresh_comparison_marking(self):
        prior = self.comparison_mark.currentData()
        setup_options(self.comparison_mark, [("외관 연구용 · 마킹 미실행", None), *(
            (f"{model['name']} · {model['id']}", model["id"]) for model in self.catalog.models()
            if model["kind"] == "marking" and model["approved"])], prior)

    def refresh_experiments(self, selection=None, report=None):
        prior = selection or self.comparison_experiment.currentData()
        training_prior = selection or self.training_experiment.currentData()
        entries = []
        for path in sorted(comparison_root(self.catalog).glob("*/experiment.json"),
                           key=lambda path: path.stat().st_mtime, reverse=True):
            config = read_json(path)
            entries.append((f"{path.parent.name} · {config['version']}", str(path.parent)))
        setup_options(self.training_experiment, [("새 비교 실험", None), *entries], training_prior)
        setup_options(self.comparison_experiment, entries, prior)
        self.show_training_stages()
        self.comparison_selection(report)

    def comparison_selection(self, report=None):
        selected = self.comparison_experiment.currentData()
        frozen = None
        records, reports, ratio = {}, [], None
        if selected:
            root = Path(selected)
            records = model_records(root)
            ratio = read_json(root / "experiment.json")["ratio"]
            lock = root / "frozen.json"
            if lock.is_file():
                frozen = read_json(lock)["spec"]
            test = root / "비교-독립시험.json"
            if test.is_file():
                reports.append(("고정 독립 시험 결과", str(test)))
            reports.extend((f"검증 · {path.parent.name}", str(path)) for path in sorted(
                root.glob("evaluations/*/비교-검증.json"), key=lambda p: p.stat().st_mtime, reverse=True))
        prior_ratio = self.hybrid_detector.currentData()
        choices = [(stage_name(key), 0 if key == "A" else int(key.split("-")[1]))
                   for key in sorted(records, key=stage_order) if key != "C"]
        positive = [entry for entry in choices if entry[1]]
        choices = positive or choices
        selected_ratio = prior_ratio if prior_ratio in {value for _, value in choices} else ratio
        setup_options(self.hybrid_detector, choices, frozen["hybrid_ratio"] if frozen else selected_ratio)
        self.refresh_primary()
        if frozen:
            self.comparison_mark.setCurrentIndex(max(0, self.comparison_mark.findData(
                (frozen.get("marking") or {}).get("id"))))
            self.comparison_primary.setCurrentIndex(self.comparison_primary.findData(frozen["primary"]))
            self.benchmark_device.setCurrentIndex(self.benchmark_device.findData(frozen["device"]))
            for control, key in ((self.det_threshold, "detection"), (self.cls_good_threshold, "good_max"),
                                 (self.cls_bad_threshold, "defective_min"), (self.review_margin, "review_margin")):
                control.setValue(frozen["thresholds"][key])
        for control in (self.hybrid_detector, self.comparison_primary, self.benchmark_device, self.det_threshold,
                        self.cls_good_threshold, self.cls_bad_threshold, self.review_margin, self.comparison_mark):
            control.setEnabled(bool(selected and not frozen))
        self.validation_button.setEnabled(bool(selected and records and not frozen))
        has_validation = any("검증 ·" in label for label, _ in reports)
        self.test_button.setEnabled(bool(selected and has_validation))
        self.test_button.setText("고정 독립 시험 열기 / 재시도" if frozen else "검증 설정 고정 및 독립 시험")
        setup_options(self.comparison_report, reports, report or self.comparison_report.currentData())
        self.load_comparison_report()

    def refresh_primary(self):
        exp = self.comparison_experiment.currentData()
        ratio = self.hybrid_detector.currentData()
        prior = self.comparison_primary.currentData()
        records = model_records(exp) if exp else {}
        choices = variants(sorted(records), ratio or 0) if any(key != "C" for key in records) else {}
        setup_options(self.comparison_primary, [(variant_name(key), key) for key in choices], prior)

    def run_comparison_validation(self):
        exp = self.comparison_experiment.currentData()
        if not exp:
            raise StudioError("비교 실험을 선택해 주세요.")
        thresholds = Thresholds(self.det_threshold.value(), self.cls_good_threshold.value(),
                                self.cls_bad_threshold.value(), self.review_margin.value())
        self.start_job("compare_eval", directory=Path(exp) / "evaluations", experiment=exp, split="val",
                       device=self.benchmark_device.currentData(), hybrid_ratio=self.hybrid_detector.currentData(),
                       primary=self.comparison_primary.currentData(), thresholds=vars(thresholds),
                       mark_model=self.comparison_mark.currentData())

    def run_comparison_test(self):
        exp = self.comparison_experiment.currentData()
        if not exp:
            raise StudioError("비교 실험을 선택해 주세요.")
        exp = Path(exp)
        report = exp / "비교-독립시험.json"
        if report.is_file():
            self.comparison_selection(str(report))
            return
        frozen = exp / "frozen.json"
        selected = read_json(frozen)["validation"] if frozen.is_file() else self.comparison_report.currentData()
        if not selected or read_json(selected)["split"] != "val":
            raise StudioError("독립 시험에 고정할 검증 보고서를 선택해 주세요.")
        if not frozen.is_file() and not confirm(self, "독립 시험 고정",
                "선택한 검증 보고서의 모델·기준값·융합 정책을 고정하고 독립 시험을 실행할까요? "
                "시험 표본은 이후 실험의 기준 조정에 사용할 수 없습니다."):
            return
        self.start_job("compare_eval", directory=exp / "evaluations", experiment=str(exp), split="test", validation=selected)

    def open_comparison_report(self):
        report = self.comparison_report.currentData()
        if not report:
            raise StudioError("저장된 비교 보고서를 선택해 주세요.")
        reveal(Path(report).parent)

    def load_comparison_report(self):
        selected = self.comparison_report.currentData()
        self.comparison_result = read_json(selected) if selected else None
        result = self.comparison_result
        prior = self.detail_variant.currentData()
        choices = [(variant_name(key), key) for key in result["results"]] if result else []
        setup_options(self.detail_variant, choices, prior)
        self.show_comparison_results()
        self.threshold_sweep.setRowCount(0)
        if result and result["split"] == "val":
            for i, row in enumerate(result["sweep"]):
                self.put_row(self.threshold_sweep, i, [variant_name(row["variant"]), f"{row['detection']:.2f}",
                             *[percent(row[k]) for k in ("escape_rate", "false_reject_rate", "review_rate", "error_rate")]])

    def show_comparison_results(self):
        if not hasattr(self, "metrics_table"):
            return
        self.metrics_table.setRowCount(0)
        result = self.comparison_result
        if not result:
            self.comparison_note.setText("완료된 검증 또는 독립 시험 보고서를 선택하세요.")
            self.show_comparison_detail()
            return
        field = self.result_basis.currentData()
        group = next(iter(result["results"].values()))
        matched = group["identified_products"]
        spec = result["spec"]
        values = spec["thresholds"]
        label = "독립 시험 고정" if result["split"] == "test" else "검증"
        good, bad = group.get("identified_good"), group.get("identified_bad")
        physical = f" (양품 {good} · 불량 {bad})" if good is not None else ""
        self.comparison_note.setText(f"{label} · {group['image_count']}장 · 실제 제품 ID {matched}개{physical} · "
                                     f"ID 미확인 {group['units'] - matched}장(개별 집계) · "
                                     f"{'CPU' if spec['device'] == 'cpu' else 'GPU'} · 검증 우선 전략 {variant_name(spec['primary'])}\n"
                                     f"검출 {values['detection']:.2f} · 분류 양품 상한 {values['good_max']:.2f} · "
                                     f"불량 하한 {values['defective_min']:.2f} · 검토 폭 {values['review_margin']:.2f} · "
                                     f"하이브리드 양품 비율 {spec['hybrid_ratio']}%")
        marks = result.get("marking_metrics")
        if marks:
            self.comparison_note.setText(self.comparison_note.text() + "\n"
                f"공통 마킹 모델 {spec['marking']['id']} · 검출 재현율 {percent(marks['detection_recall'])} · "
                f"누락 제품 미검률 {percent(marks['missing_escape_rate'])} · 마킹 과검률 {percent(marks['false_missing_reject_rate'])}")
        self.metrics_table.horizontalHeaderItem(9).setText("불량 차단율" if field == "handled" else "불량 재현율")
        for i, (key, report) in enumerate(result["results"].items()):
            stats = report[field]
            self.put_row(self.metrics_table, i, [variant_name(key), report["good"], report["bad"],
                        *[stats[k] for k in ("tp", "fp", "tn", "fn")],
                        *[percent(stats[k]) for k in ("escape_rate", "false_reject_rate", "recall", "precision")],
                        percent(report["handled"]["review_rate"]), percent(report["handled"]["error_rate"]),
                        ms(report["product_mean_ms"]), ms(report["product_p95_ms"]), percent(stats["coverage"])])
        self.show_comparison_detail()

    def show_comparison_detail(self):
        if not hasattr(self, "error_gallery"):
            return
        self.error_gallery.clear()
        result, key = self.comparison_result, self.detail_variant.currentData()
        if not result or not key:
            self.matrix_label.clear()
            return
        report = result["results"][key]
        basis = self.result_basis.currentData()
        field = "raw" if basis == "raw" else "status"
        stats = report[basis]
        matrix = stats["matrix"]
        lines = [f"정답 {QUALITY[cat]} → " + " · ".join(f"{STATE_NAMES[status]} {matrix[cat][status]}" for status in STATES)
                 for cat in QUALITY]
        lines.append("결함별 제품 재현율 · " + (" / ".join(
            f"{name} {percent(row['recall'])} ({row['caught']}/{row['total']})" for name, row in stats["defects"].items()) or "—"))
        objects = report["object_metrics"]
        lines.append(f"상자 기준 IoU 0.5 · 정밀도 {percent(objects['precision'])} · "
                     f"재현율 {percent(objects['recall'])} · 모델 불일치 제품 {report['disagreement']}개")
        self.matrix_label.setText("\n".join(lines))
        mode = self.error_filter.currentData()
        allowed = set()
        for product in report["products"]:
            value = product[field]
            if (mode == "all" or mode == value or (mode == "fn" and product["category"] == "bad" and value == "OK")
                    or (mode == "fp" and product["category"] == "good" and
                        (value == "NG" or (field == "status" and value in {"REVIEW", "ERROR"})))
                    or (mode == "disagreement" and product["disagreement"])):
                allowed.update(product["image_ids"])
        for row in report["images"]:
            if row["sha"] in allowed:
                item = QListWidgetItem(f"{STATE_NAMES[row[field]]} · {row['name']}")
                item.setData(Qt.UserRole, row)
                self.error_gallery.addItem(item)
        if self.error_gallery.count():
            self.error_gallery.setCurrentRow(0)

    def show_comparison_image(self, item):
        if not item:
            self.comparison_preview.load({})
            self.sample_detail.clear()
            return
        row = item.data(Qt.UserRole)
        preview = {**row, "status": "REVIEW"} if row["status"] == "ERROR" else row
        try:
            self.comparison_preview.load(preview)
        except (OSError, ValueError):
            self.comparison_preview.load({})
        outcomes = (f"외관 {row['appearance_status']} · 마킹 {row['marking']['status']} · 최종 {row['status']}\n"
                    if "marking" in row else "")
        self.sample_detail.setText(outcomes + f"{QUALITY[row['category']]} · {row['product_id'] or '제품 ID 미확인'} · "
                                   f"검출 점수 {self.format_cell(row['detector_score'])} · "
                                   f"분류 불량 점수 {self.format_cell(row['classifier_score'])}\n{row['reason']}")
