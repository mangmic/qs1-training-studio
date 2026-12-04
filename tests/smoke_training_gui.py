"""Exercise actual training, live events, stop, and resume through the Windows GUI."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog

from qs1_studio.core import digest
from qs1_studio.datasets import build_dataset, read_results
from qs1_studio.jobs import job_result
from qs1_studio.store import Catalog
from qs1_studio.training_preferences import hardware_probe
from qs1_studio.ui import STYLE, StudioWindow
from tests.smoke_pipeline import synthetic
from tests.test_fixed_roi import picture


def main():
    root = Path(sys.argv[1]).resolve()
    weights = Path(sys.argv[2]).resolve(strict=True)
    root.mkdir(parents=True, exist_ok=False)
    catalog = Catalog(root / "자료")
    synthetic(catalog, root)
    pending = root / "미완료.bmp"
    pending.write_bytes(picture(909))
    catalog.import_image(pending, "unknown", "합성", "정면")
    dataset = build_dataset(catalog, scope="ready")
    previous = catalog.register_model(weights, "비교용 기존 모델", "yolo26n")
    original = digest(weights)
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = StudioWindow(catalog.root)
    window.show()
    facts = hardware_probe()
    window.training_hardware = facts
    window.update_batch_hint()
    window.nav.setCurrentRow(3)
    window.train_data.setCurrentIndex(window.train_data.findData(str(dataset)))
    window.weights.setText(str(weights))
    window.epochs.setValue(4)
    window.size.setValue(128)
    window.batch.setValue(8)
    if not facts["cuda"]:
        window.device.setCurrentIndex(window.device.findData("cpu"))
    window.train_name.setText("격리 학습 중지 재개")
    errors, completions, progress = [], [], []
    window.show_error = errors.append
    stop_requested = False
    screenshots = []

    def epoch(event):
        nonlocal stop_requested
        if "epoch" not in event:
            return
        progress.append({"epoch": event["epoch"], "device": event["device_used"],
                         "loss": window.train_loss.text(), "metrics": window.train_live_metrics.text(),
                         "elapsed": window.train_status.text(), "progress": window.train_progress.value()})
        if event["epoch"] == 1 and not stop_requested:
            stop_requested = True
            screenshot = root / "학습 진행.png"
            window.grab().save(str(screenshot))
            screenshots.append(str(screenshot))
            QTest.mouseClick(window.train_stop_btn, Qt.LeftButton)

    def completed(folder, result):
        completions.append((folder, result))
        if len(completions) == 1 and result["state"] == "stopped" and (folder / "recovery.pt").is_file():
            def resume():
                def pick(parent, title, field, labels, index, editable):
                    return labels[0], True
                with patch.object(QInputDialog, "getItem", side_effect=pick):
                    QTest.mouseClick(window.train_resume_btn, Qt.LeftButton)
            QTimer.singleShot(100, resume)
        else:
            app.quit()

    window.worker.event.connect(epoch)
    window.worker.completed.connect(completed)
    with patch("qs1_studio.ui_training.preview_dataset", return_value=True):
        QTest.mouseClick(window.train_start_btn, Qt.LeftButton)
        QTimer.singleShot(150000, app.quit)
        app.exec()
    if window.worker.folder:
        window.worker.process.kill()
        window.worker.process.waitForFinished(5000)
    assert not errors, errors
    assert [result["state"] for _, result in completions] == ["stopped", "completed"], completions
    folder = completions[-1][0]
    assert completions[0][0] == folder
    result = job_result(folder)
    assert result["epoch"] == 4 and Path(result["best"]).is_file()
    assert [row["epoch"] for row in read_results(Path(result["artifacts"]) / "results.csv")] == [1, 2, 3, 4]
    assert any("미측정" not in item["metrics"] for item in progress), progress
    assert catalog.model(previous)["sha"] == original == digest(weights)
    assert len(catalog.models()) == 1
    print(json.dumps({"qt": app.platformName(), "hardware": facts, "selected": 60, "registered": 61,
                      "device": result["parameters"]["device_used"], "events": progress,
                      "stopped": True, "resumed_epoch": 4, "previous_model_preserved": True,
                      "worker_log": str(folder / "worker.log"), "screenshots": screenshots}, ensure_ascii=False))
    window.close()


if __name__ == "__main__":
    main()
