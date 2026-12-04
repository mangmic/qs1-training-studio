"""Stop through the Qt controller and resume a real run from its checkpoint."""
import sys
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QTimer

from qs1_studio.core import read_json
from qs1_studio.datasets import read_results
from qs1_studio.jobs import job_result, plan_job
from qs1_studio.ui_support import JobProcess


def main():
    app = QCoreApplication([])
    baseline = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]).resolve()
    options = read_json(baseline / "plan.json")["options"]
    options.update(device="cpu", imgsz=160, epochs=4)
    folder = plan_job(dest, "train", options=options)
    controller = JobProcess(dest)
    result = {}

    def event(data):
        if data.get("epoch") == 1 and "first" not in result:
            controller.stop()

    def verify(path, info):
        if "first" not in result:
            result["first"] = info
            if info["state"] == "stopped" and (folder / "recovery.pt").is_file():
                QTimer.singleShot(0, lambda: controller.start(folder, resume=True))
                return
        else:
            result["second"] = info
        app.quit()

    controller.event.connect(event)
    controller.completed.connect(verify)
    controller.start(folder)
    QTimer.singleShot(150000, app.quit)
    app.exec()
    if controller.folder:
        controller.process.kill()
        controller.process.waitForFinished(5000)
    assert result.get("first", {}).get("state") == "stopped", result
    assert result.get("second", {}).get("state") == "completed", result
    verified = job_result(folder)
    assert verified["epoch"] == 4, verified
    history = read_results(Path(verified["artifacts"]) / "results.csv")
    assert [row["epoch"] for row in history] == [1, 2, 3, 4], history
    print("Stopped after checkpoint; resumed through epoch 4 with verified artifacts.")


if __name__ == "__main__":
    main()
