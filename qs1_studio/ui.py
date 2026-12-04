"""Main window for QS1 AI Training Studio."""
import json
import logging
import sys
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QEvent, QLibraryInfo, QLockFile, QProcess, QThreadPool, Qt, QTimer, QTranslator, Signal
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QDialog, QFileDialog,
                               QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QScrollArea, QStackedWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .annotator import executable
from .annotation_reset import recover_operations
from .core import StudioError, app_root, read_json
from .jobs import plan_job
from .store import Catalog
from .ui_annotation import AnnotationPages
from .ui_comparison import ComparisonPages
from .ui_data import DataPages, note, reveal
from .ui_models import ModelPages
from .ui_marking import MarkingPages
from .ui_views import ViewPages
from .ui_roi_recipes import FixedRecipePages
from .recipes import recipe_key
from .ui_support import Background, JobProcess, buttons, confirm
from .ui_training import TrainingPages

STYLE = """
QWidget { background: #101925; color: #edf4fd; }
QStatusBar, QStatusBar QWidget { background: #131f2e; color: #acbed2; }
QFrame#rail, QFrame#rail QWidget { background: #142131; }
QFrame#rail { border-right: 1px solid #2b3b50; }
QLabel#brand { font-size: 30px; font-weight: 800; color: #67e5d0; }
QLabel#brandTitle { font-size: 14px; font-weight: 600; color: #e6f3f9; }
QLabel#pageTitle { font-size: 30px; font-weight: 700; }
QLabel[muted="true"] { color: #a7b9cf; }
QLabel#cardValue { color: #67e5d0; font-size: 32px; font-weight: 700; }
QFrame#card, QFrame#card QWidget { background: #192536; }
QFrame#card { border: 1px solid #2b3b50; border-radius: 10px; }
QPushButton { background: #213149; border: 1px solid #3a4b65; border-radius: 6px; padding: 7px 10px; }
QPushButton:hover { background: #2b4260; }
QPushButton:disabled { color: #8795a7; background: #172332; border-color: #28394a; }
QPushButton#primary { color: #0e292c; background: #67e5d0; border: 1px solid #67e5d0; font-weight: 700; }
QPushButton#primary:disabled { color: #8795a7; background: #172332; border-color: #28394a; }
QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QListWidget, QTableWidget {
  background: #172334; border: 1px solid #32445a; border-radius: 5px;
  selection-background-color: #385675; selection-color: white; }
QLineEdit, QComboBox, QAbstractSpinBox { padding: 5px 6px; }
QPlainTextEdit { padding: 5px; }
QListWidget#navigation { border: 0; outline: 0; }
QListWidget#navigation::item { min-height: 36px; padding: 2px 10px; margin: 1px 0; }
QListWidget#navigation::item:selected { background: #28515b; color: #cafff7; border-radius: 6px; }
QListWidget::item:selected { background: #385675; }
QTabWidget::pane { border: 1px solid #32445a; }
QTabBar::tab { background: #213149; padding: 7px 13px; }
QTabBar::tab:selected { background: #28515b; }
QHeaderView::section { background: #22334a; color: #e5effc; border: 0; padding: 6px 5px; }
QProgressBar { background: #172334; border: 1px solid #334962; border-radius: 6px; text-align: center;
  min-height: 22px; color: #f5fafa; }
QProgressBar::chunk { background: #2c827a; border-radius: 5px; }
QMenu#imageMenu { background: #192536; border: 1px solid #3a4b65; border-radius: 5px; padding: 4px; }
QMenu#imageMenu::item { padding: 7px 16px; border-radius: 4px; }
QMenu#imageMenu::item:selected { background: #31506a; }
QMenu#imageMenu::item:disabled { color: #8795a7; }
QMenu#imageMenu::separator { height: 1px; background: #34465b; margin: 4px 8px; }
QPushButton#galleryFilter:checked { background: #28515b; color: #cafff7; }
QWidget#galleryFilterPanel { background: #152131; border: 1px solid #32445a; border-radius: 5px; }
QWidget#galleryFilterPanel QLabel { background: transparent; }
"""

class LogFormat(logging.Formatter):
    def format(self, record):
        item = {"time": self.formatTime(record), "level": record.levelname,
                "logger": record.name, "message": record.getMessage()}
        if record.exc_info:
            item["exception"] = self.formatException(record.exc_info)
        return json.dumps(item, ensure_ascii=False)


class StudioWindow(QMainWindow, DataPages, AnnotationPages, TrainingPages, ModelPages, ComparisonPages,
                   MarkingPages, ViewPages, FixedRecipePages):
    annotation_progress = Signal(str)

    def __init__(self, root):
        super().__init__()
        self.catalog = Catalog(root)
        recover_operations(self.catalog)
        self.background = None
        self.mode = None
        self.finished_training = None
        self.closing = False
        self.annotation_process = None
        self.annotator_launching = False
        self.annotator_selection = None
        self.annotation_request_seq = 0
        self.latest_annotation_request = None
        self.active_annotation_session = None
        self.pending_annotation_session = None
        self.worker = JobProcess(self.catalog.root, self)
        self.worker.event.connect(self.worker_event)
        self.worker.output.connect(self.worker_log)
        self.worker.completed.connect(self.worker_done)
        self.worker.status.connect(self.worker_controls)
        self.setWindowTitle("QS1 AI Training Studio")
        self.resize(1230, 830)
        self.setMinimumSize(850, 560)
        central = QWidget()
        body = QHBoxLayout(central)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        rail = QFrame(objectName="rail")
        rail.setFixedWidth(198)
        sidebar = QVBoxLayout(rail)
        sidebar.setContentsMargins(16, 22, 14, 15)
        title = QLabel("QS1", objectName="brand")
        subtitle = QLabel("AI Training Studio", objectName="brandTitle")
        sidebar.addWidget(title)
        sidebar.addWidget(subtitle)
        sidebar.addSpacing(15)
        self.nav = QListWidget(objectName="navigation")
        sidebar.addWidget(self.nav, 1)
        self.gpu_label = note("GPU 상태 확인 중")
        sidebar.addWidget(self.gpu_label)
        body.addWidget(rail)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        for page in (self.dashboard_page, self.data_page, self.label_page, self.train_page,
                     self.results_page, self.verify_page, self.model_page, self.comparison_page,
                     self.roi_recipe_page, self.settings_page):
            page()
        self.refresh_fixed_versions()
        self.annotation_progress.connect(self.annotation_status_message, Qt.QueuedConnection)
        self.nav.currentRowChanged.connect(self.navigate)
        self.nav.setCurrentRow(0)
        self.train_start_btn.setObjectName("primary")
        self.worker_controls(False)
        self.refresh_gallery()
        self.refresh_datasets()
        self.refresh_runs()
        self.refresh_models()
        self.refresh_experiments()
        if self.run_combo.count():
            self.finished_training = Path(self.run_combo.currentData())
            self.worker_controls(False)
        self.gpu = QProcess(self)
        self.gpu.finished.connect(self.gpu_result)
        self.gpu.errorOccurred.connect(lambda _: self.gpu_label.setText("NVIDIA GPU 모니터링을 사용할 수 없습니다."))
        self.monitor = QTimer(self, interval=3500)
        self.monitor.timeout.connect(self.poll_gpu)
        self.monitor.start()
        self.annotation_monitor = QTimer(self, interval=500)
        self.annotation_monitor.timeout.connect(self.monitor_annotation)
        self.annotation_monitor.start()
        self.poll_gpu()
        self.statusBar().showMessage("준비")

    def on_page(self, title, subtitle, *, scrollable=True):
        view = QWidget()
        self.page = QVBoxLayout(view)
        self.page.setContentsMargins(24, 18, 24, 20)
        self.page.setSpacing(10)
        self.page.addWidget(QLabel(title, objectName="pageTitle"))
        if subtitle:
            self.page.addWidget(note(subtitle))
            self.page.addSpacing(3)
        self.nav.addItem(title)
        if not scrollable:
            self.stack.addWidget(view)
            return
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(view)
        self.stack.addWidget(scroll)

    def monitor_annotation(self):
        if self.annotation_process is not None or self.pending_annotation_session:
            self.safe(self.annotation_tick)

    def navigate(self, index):
        self.stack.setCurrentIndex(index)
        if index == 0:
            self.refresh_dashboard()
        elif self.nav.item(index) and self.nav.item(index).text() == "AI 모델 학습":
            self.start_hardware_check()

    def dashboard_page(self):
        self.on_page("대시보드", "이미지 등록부터 라벨링, 학습, 운영 모델 검증까지 진행합니다.")
        cards = QHBoxLayout()
        self.cards = []
        for label in ("등록 이미지", "전체 라벨링 완료", "데이터셋 버전", "등록 모델"):
            panel = QFrame(objectName="card")
            content = QVBoxLayout(panel)
            content.setContentsMargins(14, 14, 14, 14)
            content.addWidget(note(label))
            value = QLabel("0", objectName="cardValue")
            content.addWidget(value)
            self.cards.append(value)
            cards.addWidget(panel, 1)
        self.page.addLayout(cards)
        self.dashboard_info = note("")
        self.page.addWidget(self.dashboard_info)
        self.page.addLayout(buttons(("이미지 관리 열기", lambda: self.nav.setCurrentRow(1)),
                                    ("데이터 라벨링 열기", lambda: self.nav.setCurrentRow(2)),
                                    ("AI 모델 학습 열기", lambda: self.nav.setCurrentRow(3))))
        recent = QHBoxLayout()
        for title, key in (("최근 데이터셋 버전", "recent_datasets"), ("최근 등록 모델", "recent_models")):
            panel = QFrame(objectName="card")
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(14, 12, 14, 12)
            layout.addWidget(QLabel(title))
            listing = note("")
            listing.setTextInteractionFlags(Qt.TextSelectableByMouse)
            listing.setMinimumHeight(72)
            layout.addWidget(listing)
            setattr(self, key, listing)
            recent.addWidget(panel, 1)
        self.page.addSpacing(8)
        self.page.addLayout(recent)
        self.page.addStretch()

    def refresh_dashboard(self):
        stats = self.catalog.stats()
        counts = self.catalog.annotation_totals()
        datasets = self.catalog.datasets()
        models = self.catalog.models()
        for control, value in zip(self.cards, (sum(item["total"] for item in stats),
                                               counts["overall_ready"], len(datasets), len(models))):
            control.setText(f"{value:,}")
        quality = dict((row["category"], row["total"]) for row in stats)
        prod = self.catalog.setting(recipe_key("QS1"), "미지정")
        self.dashboard_info.setText(f"품질 분류  ·  양품 {quality.get('good', 0):,}장  ·  "
                                    f"불량 {quality.get('bad', 0):,}장  ·  미분류 {quality.get('unknown', 0):,}장\n"
                                    f"QS1 운영 레시피  ·  {prod}")
        self.recent_datasets.setText("\n".join(
            f"{row['version']}   ·   {sum(json.loads(row['counts']).values())}장" for row in datasets[:4])
            or "이미지를 등록한 뒤 학습 페이지에서 버전을 생성하세요.")
        self.recent_models.setText("\n".join(
            f"{row['name']}   ·   {row['arch'].upper()}" for row in models[:4])
            or "학습이 끝나면 모델을 저장할 수 있습니다.")

    def settings_page(self):
        self.on_page("환경 설정", "라벨링 도구, 출력 위치 및 로컬 실행 환경을 관리합니다.")
        form = QFormLayout()
        self.annotation_path = QLineEdit(self.catalog.setting("annotator", ""))
        self.run_path = QLineEdit(self.catalog.setting("output", ""))
        self.run_path.setPlaceholderText(str(self.catalog.root / "학습"))
        self.annotator_cli = QCheckBox("시작 시 라벨링 폴더 열기 · 지원 CLI 사용")
        self.annotator_cli.setChecked(self.catalog.setting("annotator_cli", True))
        self.annotation_profile = QCheckBox("라벨링 실행 중 CPU·메모리·디스크·GPU 기록")
        self.annotation_profile.setChecked(self.catalog.setting("annotator_profile", False))
        for title, field, label, callback in (
                ("X-AnyLabeling 실행 파일", self.annotation_path, "실행 파일 찾기", self.pick_annotation),
                ("학습 출력 폴더", self.run_path, "폴더 찾기", self.pick_output)):
            line = QHBoxLayout()
            line.addWidget(field, 1)
            line.addLayout(buttons((label, lambda checked=False, fn=callback: self.safe(fn))))
            form.addRow(title, line)
        form.addRow("X-AnyLabeling 시작 옵션", self.annotator_cli)
        form.addRow("성능 진단 (선택)", self.annotation_profile)
        form.addRow("작업 자료 위치", QLabel(str(self.catalog.root)))
        self.page.addLayout(form)
        self.page.addLayout(buttons(("자동 경로 탐색", lambda: self.safe(self.find_annotation)),
                                    ("실행 테스트", lambda: self.safe(self.test_annotation)),
                                    ("성능 진단 보기", lambda: self.safe(self.annotation_performance)),
                                    ("오류 로그 확인", lambda: self.safe(self.annotation_diagnostics)),
                                    ("로그 복사", lambda: self.safe(self.annotation_diagnostics, True))))
        verified = self.catalog.setting("annotator_verified", {})
        details = f"확인된 버전 {verified['version']} · {verified['path']}" if verified else "실행 파일 선택 후 실행 테스트를 시작할 수 있습니다."
        self.annotation_feedback = note(details)
        self.page.addWidget(self.annotation_feedback)
        self.page.addLayout(buttons(("설정 저장", lambda: self.safe(self.save_settings)),
                                    ("시스템 정보 확인", lambda: self.safe(self.start_job, "info")),
                                    ("작업 자료 폴더 열기", lambda: self.safe(reveal, self.catalog.root))))
        self.system = QPlainTextEdit()
        self.system.setReadOnly(True)
        self.system.setPlaceholderText("시스템 정보 확인을 누르면 Python, CUDA 및 ONNX 실행 환경을 확인합니다.")
        self.page.addWidget(self.system, 1)

    def pick_annotation(self):
        path, _ = QFileDialog.getOpenFileName(self, "X-AnyLabeling 실행 파일 선택", "", "실행 파일 (*.exe)")
        if path:
            self.annotation_path.setText(path)

    def pick_output(self):
        path = QFileDialog.getExistingDirectory(self, "학습 출력 폴더 선택")
        if path:
            self.run_path.setText(path)

    def save_settings(self):
        annotation_path = self.annotation_path.text().strip()
        output = self.run_path.text().strip()
        if annotation_path:
            annotation_path = str(executable(annotation_path))
        if output:
            output = str(Path(output).resolve())
            Path(output).mkdir(parents=True, exist_ok=True)
        self.catalog.set("annotator", annotation_path)
        if self.catalog.setting("annotator_verified", {}).get("path") != annotation_path:
            self.catalog.set("annotator_verified", {})
            self.annotation_feedback.setText("실행 테스트에서 변경한 경로의 창을 확인할 수 있습니다.")
        self.catalog.set("annotator_cli", self.annotator_cli.isChecked())
        self.catalog.set("annotator_profile", self.annotation_profile.isChecked())
        self.catalog.set("output", output)
        self.refresh_runs()
        self.statusBar().showMessage("환경 설정을 저장했습니다.", 6000)

    def output_dir(self):
        return Path(self.catalog.setting("output") or self.catalog.root / "학습").resolve()

    def show_system(self, info):
        devices = info.get("devices", [])
        lines = [f"운영 체제 · {info['os']}", f"Python · {info['python']}", f"PyTorch · {info['torch']}",
                 f"Ultralytics · {info['ultralytics']}", f"CUDA · {'가능' if info['cuda'] else '사용 불가'}",
                 f"PyTorch CUDA 빌드 · {info['cuda_version'] or '없음'}",
                 f"ONNX Runtime 공급자 · {', '.join(info['providers'])}"]
        for gpu in devices:
            lines.append(f"{gpu['name']} · 사용 가능 {gpu['free']:,} / {gpu['total']:,} MiB")
        self.system.setPlainText("\n".join(lines))

    def poll_gpu(self):
        if self.gpu.state() == QProcess.NotRunning:
            self.gpu.start("nvidia-smi.exe", ["--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                              "--format=csv,noheader,nounits"])

    def gpu_result(self, code, _):
        data = bytes(self.gpu.readAllStandardOutput()).decode(errors="replace").strip().splitlines()
        self.gpu_readings = data if code == 0 else []
        if code != 0 or not data:
            self.gpu_label.setText("GPU 사용량을 읽을 수 없습니다.")
            return
        columns = [field.strip() for field in data[0].split(",")]
        if len(columns) == 4:
            name, util, used, total = columns
            self.gpu_label.setText(f"{name}\n사용률 {util}% · {used}/{total} MiB")
            if self.mode in {"train", "compare_train"}:
                self.render_training_device()
            if self.annotation_process is not None and util.isdigit() and used.isdigit():
                self.annotation_process.gpu_sample(int(util), int(used))

    def start_background(self, message, fn, done, *, failed=None):
        if self.background is not None:
            raise StudioError("다른 자료 작업이 실행 중입니다.")
        self.statusBar().showMessage(message)
        task = Background(fn, self)
        self.background = task
        task.answered.connect(lambda value, error: self.background_done(value, error, done, failed), Qt.QueuedConnection)
        task.finished.connect(task.deleteLater)
        task.start()

    def background_done(self, value, error, done, failed=None):
        self.background = None
        self.statusBar().showMessage("준비")
        if error:
            (failed or self.show_error)(error)
        else:
            self.safe(done, value)

    def start_job(self, mode, directory=None, **params):
        if self.worker.folder is not None:
            raise StudioError("다른 작업이 실행 중입니다.")
        base = Path(directory or self.catalog.root / "작업").resolve()
        if mode == "train":
            roots = self.catalog.setting("run_roots", [])
            if str(base) not in roots:
                self.catalog.set("run_roots", [*roots, str(base)])
        folder = plan_job(base / (mode + "-" + uuid4().hex[:10]), mode, **params)
        self.launch_job(folder, mode)

    def launch_job(self, folder, mode, resume=False):
        self.mode = mode
        if mode in {"train", "compare_train"}:
            if mode == "train":
                self.finished_training = None
            self.log_view.clear()
            self.train_tabs.setCurrentIndex(self.train_logs_index)
            self.train_status.setText("학습 환경을 준비하는 중")
            self.train_progress.setRange(0, 1)
            self.train_progress.setValue(0)
            self.train_progress.setFormat("준비 중")
            self.train_loss.setText("학습 손실 미측정   ·   검증 손실 미측정")
            self.train_live_metrics.setText("정밀도 · 재현율 · mAP 미측정")
            self.train_device_status.setText("실제 장치 미측정")
            self.training_actual_device = None
            self.live_epochs.clear()
            self.live_loss_chart.load([])
        self.worker.start(folder, resume)
        self.statusBar().showMessage("작업 진행 중")

    def worker_controls(self, running):
        self.train_start_btn.setEnabled(not running)
        self.train_stop_btn.setEnabled(running)
        self.train_resume_btn.setEnabled(not running)
        self.train_save_btn.setEnabled(not running and bool(self.finished_training))

    def worker_log(self, line):
        if self.mode in {"train", "compare_train"}:
            self.log_view.appendPlainText(line)

    def render_training_device(self):
        device = getattr(self, "training_actual_device", None)
        data = getattr(self, "gpu_readings", [])
        if device == "cpu":
            label = "CPU"
        elif device and device.isdigit():
            label = f"CUDA GPU {device} · 사용률 미측정"
            if int(device) < len(data):
                live = [field.strip() for field in data[int(device)].split(",")]
                if len(live) == 4:
                    name, util, used, total = live
                    label = f"CUDA GPU {device} · {name} · 사용률 {util}% · {used}/{total} MiB"
        else:
            label = "미측정"
        self.train_device_status.setText(f"실제 장치 · {label}")

    def worker_event(self, event):
        if event.get("message"):
            self.worker_log(event["message"])
            self.statusBar().showMessage(event["message"])
        if self.mode == "compare_train" and event.get("stage"):
            self.show_training_stages(event)
        if self.mode in {"train", "compare_train"} and "device_used" in event:
            self.training_actual_device = str(event["device_used"])
            self.render_training_device()
        if self.mode not in {"train", "compare_train"} or "epoch" not in event:
            return
        epoch, total = event["epoch"], event["epochs"]
        self.train_progress.setRange(0, total)
        self.train_progress.setFormat("%v / %m 에폭  ·  %p%")
        self.train_progress.setValue(epoch)
        def duration(seconds):
            if seconds is None:
                return "미측정"
            seconds = int(seconds)
            return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"
        self.train_status.setText(f"{epoch} / {total} 에폭 · 경과 {duration(event.get('seconds'))} · "
                                  f"예상 남은 시간 {duration(event.get('remaining_seconds'))}")
        losses = event.get("losses", {})
        a, b = ([v for k, v in losses.items() if k.startswith(key) and "loss" in k]
                for key in ("train/", "val/"))
        self.train_loss.setText(f"학습 손실 {sum(a):.4f}" if a else "학습 손실 미측정")
        self.train_loss.setText(self.train_loss.text() + (f" · 검증 손실 {sum(b):.4f}" if b else " · 검증 손실 미측정"))
        metrics = []
        for key, label in (("precision", "정밀도"), ("recall", "재현율"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50–95")):
            value = next((losses[k] for k in (f"metrics/{key}(B)", f"metrics/{key}(M)", f"metrics/{key}") if k in losses), None)
            metrics.append(f"{label} " + (f"{value:.2%}" if value is not None else "미측정"))
        self.train_live_metrics.setText(" · ".join(metrics))
        stage = event.get("stage")
        if getattr(self, "live_stage", None) != stage:
            self.live_epochs.clear()
            self.live_stage = stage
        self.live_epochs[epoch] = {**losses, "epoch": epoch}
        self.live_loss_chart.load([self.live_epochs[i] for i in sorted(self.live_epochs)])

    def worker_done(self, folder, info):
        mode, self.mode = self.mode, None
        state = info["state"]
        message = {"completed": "작업이 완료되었습니다.", "stopped": "작업을 중지했습니다.",
                   "failed": "작업에 실패했습니다."}[state]
        self.statusBar().showMessage(message, 9000)
        if self.closing:
            self.close()
            return
        if mode == "train":
            self.train_status.setText(message)
            if state == "completed":
                self.train_status.setText(f"학습 및 검증 완료   ·   {info['epoch']} / {info['epochs']} 에폭")
                self.finished_training = folder
                self.worker_controls(False)
                self.refresh_runs()
            else:
                self.train_progress.setFormat("중지됨" if state == "stopped" else "실패")
        elif mode == "compare_train":
            self.train_status.setText(message)
            if state != "completed":
                self.train_progress.setFormat("중지됨" if state == "stopped" else "실패")
            self.safe(self.refresh_experiments)
        elif mode == "compare_eval" and state != "completed":
            self.safe(self.comparison_selection)
        if state == "failed":
            self.show_error(info.get("message", message) + f"\n로그 · {folder / 'worker.log'}")
        elif state == "completed" and mode != "train":
            self.safe(self.finish_other_job, folder, mode, info)

    def finish_other_job(self, folder, mode, info):
        plan = read_json(folder / "plan.json")
        if mode in {"compare_train", "compare_eval"}:
            self.refresh_experiments(info["experiment"], info.get("report"))
        elif mode == "evaluate":
            model_id = plan["model"]["id"]
            if plan["save_evidence"]:
                self.catalog.update_evidence(model_id, "test", info)
                self.refresh_models(model_id)
            self.show_verification(info)
        elif mode == "export":
            model_id = plan["model"]["id"]
            self.catalog.update_evidence(model_id, "export", info)
            self.refresh_models(model_id)
            text = "일치" if info["passed"] else "불일치 또는 검출 비교 표본 부족"
            split = "검증" if info.get("split") == "val" else "시험"
            self.show_report("ONNX 대조 결과", f"{text} · {split} {info['count']}장", [info["path"]])
        elif mode == "mark_evaluate":
            self.refresh_models(plan["model_id"])
            self.show_mark_report(info)
        elif mode == "view_export":
            self.show_view_export(info)
        elif mode == "import":
            model_id = self.catalog.register_model(info["path"], info["name"], info["arch"], run=folder)
            self.refresh_models(model_id)
        elif mode == "info":
            self.show_system(info)

    def setup_table(self, table, headers):
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)

    def put_row(self, table, index, values):
        table.insertRow(index)
        for col, item in enumerate(values):
            table.setItem(index, col, QTableWidgetItem(str(item)))

    def format_cell(self, value):
        if value is None:
            return "—"
        return f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)

    def show_report(self, title, summary, lines):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(660, 390)
        layout = QVBoxLayout(dialog)
        layout.addWidget(note(summary))
        view = QPlainTextEdit("\n\n".join(str(line) for line in lines))
        view.setReadOnly(True)
        layout.addWidget(view, 1)
        layout.addLayout(buttons(("닫기", dialog.accept)))
        dialog.exec()

    def safe(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            logging.exception("Studio 작업 실패")
            self.show_error(exc)
            return None

    def show_error(self, exc):
        QMessageBox.critical(self, "작업 오류", str(exc))

    def closeEvent(self, event):
        if self.background is not None:
            self.statusBar().showMessage("자료 처리 작업이 끝난 후 다시 닫아 주세요.", 6000)
            event.ignore()
        elif self.worker.folder is not None:
            if not self.closing and confirm(self, "작업 중", "실행 중인 작업을 중지하고 닫을까요?"):
                self.closing = True
                self.safe(self.worker.stop)
            event.ignore()
        else:
            self.monitor.stop()
            self.search_timer.stop()
            self.thumbnail_loads.request([])
            self.preview_loads.request([])
            if self.gpu.state() != QProcess.NotRunning:
                self.gpu.kill()
                self.gpu.waitForFinished(1000)
            if self.hardware_runner.state() != QProcess.NotRunning:
                self.hardware_runner.kill()
                self.hardware_runner.waitForFinished(1000)
            super().closeEvent(event)


def main():
    import os
    from logging.handlers import RotatingFileHandler

    root = app_root()
    root.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(root / "studio.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(LogFormat())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    app = QApplication(sys.argv)
    app.setApplicationName("QS1 AI Training Studio")
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for font in ("malgun.ttf", "malgunbd.ttf"):
        file = font_path / font
        if file.is_file():
            QFontDatabase.addApplicationFont(str(file))
    app.setFont(QFont("Malgun Gothic", 10))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    translator = QTranslator(app)
    translator.load("qtbase_ko", QLibraryInfo.path(QLibraryInfo.TranslationsPath))
    app.installTranslator(translator)
    lock = QLockFile(str(root / "studio.lock"))
    if not lock.tryLock(0):
        QMessageBox.warning(None, "실행 중", "이 작업 자료를 사용하는 Studio가 이미 실행 중입니다.")
        return 1
    window = None
    try:
        window = StudioWindow(root)
        window.show()
        return app.exec()
    except Exception as exc:
        logging.exception("Studio 시작 실패")
        QMessageBox.critical(None, "Studio 시작 오류", str(exc))
        return 1
    finally:
        if window is not None:
            window.thumbnail_loads.request([])
            window.preview_loads.request([])
            QThreadPool.globalInstance().waitForDone(5000)
            window.deleteLater()
            app.sendPostedEvents(None, QEvent.DeferredDelete)
        lock.unlock()
