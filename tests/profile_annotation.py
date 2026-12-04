"""Measure the Windows X-AnyLabeling process against synthetic full-resolution BMPs."""
import argparse
import ctypes
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter, sleep
from unittest.mock import patch

import cv2
import numpy as np
import psutil
import yaml

MIB = 1024 ** 2
RESOLUTION = (1280, 1024)


def fixture(catalog, count):
    from qs1_studio.core import atomic_write

    width, height = RESOLUTION
    rng = np.random.default_rng(8500)
    texture = rng.integers(0, 26, (height, width), dtype=np.uint8)
    cv2.ellipse(texture, (640, 492), (486, 318), -5, 0, 360, 48, 14)
    background = cv2.cvtColor(texture + 95, cv2.COLOR_GRAY2BGR)
    for index in range(len(catalog.images()), count):
        image = background.copy()
        cv2.putText(image, f"P{3300+index}", (340, 440), cv2.FONT_HERSHEY_SIMPLEX, .7, (135, 136, 139), 2)
        cv2.putText(image, f"{index:04}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, .7, (115, 116, 120), 2)
        path = catalog.root / "입력" / f"시편_{index:04}.bmp"
        atomic_write(path, cv2.imencode(".bmp", image)[1].tobytes())
        assert catalog.import_image(path, "bad", "QS1", product_id=f"측정_{index}")
        if index % 100 == 99:
            print(f"입력 준비 {index+1}장", flush=True)
    first = catalog.images(limit=1)[0]
    catalog.set_labels({first["id"]: "0 .45 .4 .18 .04\n"})
    mark = catalog.root / "입력" / Path(first["name"]).with_suffix(".txt")
    atomic_write(mark, b"1 .30 .42 .08 .03\n")
    from qs1_studio.datasets import import_labels

    import_labels(catalog, mark.parent, "yolo")
    config = catalog.root / "X-AnyLabeling"
    config.mkdir(exist_ok=True)
    file = config / ".xanylabelingrc"
    preferences = yaml.safe_load(file.read_text(encoding="utf-8-sig")) if file.is_file() else {}
    preferences.setdefault("shortcuts", {})["toggle_annotation_checked"] = "K"
    atomic_write(file, yaml.safe_dump(preferences, allow_unicode=True).encode())


class Resources:
    def __init__(self):
        self.stop = Event()
        self.pid = None
        self.phase = "prepare"
        self.processes = {}
        self.samples = []
        self.gpu = []
        self.thread = Thread(target=self.sample, daemon=True)
        self.gpu_runner = None
        self.python_dll_s = None

    def __enter__(self):
        try:
            self.gpu_runner = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "250"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.gpu_thread = Thread(target=self.read_gpu, daemon=True)
            self.gpu_thread.start()
        except OSError:
            pass
        self.thread.start()
        return self

    def read_gpu(self):
        for line in self.gpu_runner.stdout:
            try:
                usage, memory = map(int, line.strip().split(", "))
            except ValueError:
                continue
            self.gpu.append((self.phase, usage, memory))

    def sample(self):
        studio = psutil.Process()
        disk = psutil.disk_io_counters()
        while not self.stop.is_set():
            studio_cpu = studio_rss = 0
            processes = []
            if self.pid:
                try:
                    root = psutil.Process(self.pid)
                    processes = [root, *root.children(recursive=True)]
                except psutil.Error:
                    pass
            cpu, private, rss, reads, writes = 0., 0, 0, 0, 0
            for current in [studio, *processes]:
                process = self.processes.setdefault(current.pid, current)
                try:
                    value = process.cpu_percent()
                    io = process.io_counters()
                    memory = process.memory_info()
                    if current.pid != studio.pid:
                        cpu += value
                        private += getattr(memory, "private", memory.rss)
                        rss += memory.rss
                        reads += io.read_bytes
                        writes += io.write_bytes
                        if self.python_dll_s is None and ":\\windows\\" not in process.exe().lower():
                            if any(re.search(r"python3\d*\.dll$", item.path, re.I) for item in process.memory_maps()):
                                self.python_dll_s = perf_counter() - self.spawned
                    else:
                        studio_cpu = value
                        studio_rss = memory.rss
                except (psutil.Error, OSError):
                    continue
            now_disk = psutil.disk_io_counters()
            self.samples.append((self.phase, round(cpu,1), private, rss, reads, writes, studio_cpu, studio_rss,
                                 now_disk.read_bytes - disk.read_bytes, now_disk.write_bytes - disk.write_bytes))
            self.stop.wait(.15)

    def __exit__(self, *exception):
        self.stop.set()
        self.thread.join(3)
        if self.gpu_runner:
            self.gpu_runner.terminate()
            self.gpu_runner.wait(timeout=5)
            self.gpu_thread.join(3)

    def result(self):
        active = [r for r in self.samples if r[0] == "external"]
        result = {"studio_peak_cpu_pct_one_core": max((r[6] for r in self.samples), default=None),
                  "studio_peak_rss_mib": max((r[7]/MIB for r in self.samples), default=None),
                  "physical_disk_read_mib": max((r[8]/MIB for r in self.samples), default=None),
                  "physical_disk_write_mib": max((r[9]/MIB for r in self.samples), default=None)}
        if active:
            result.update(x_peak_cpu_pct_one_core=max(r[1] for r in active),
                          x_peak_private_mib=max(r[2] for r in active)/MIB,
                          x_peak_rss_mib=max(r[3] for r in active)/MIB,
                          x_read_mib=max(r[4] for r in active)/MIB,
                          x_write_mib=max(r[5] for r in active)/MIB)
        active_gpu = [r for r in self.gpu if r[0] == "external"]
        if active_gpu:
            result.update(system_gpu_peak_pct=max(r[1] for r in active_gpu),
                          system_vram_peak_mib=max(r[2] for r in active_gpu),
                          system_vram_start_mib=self.gpu[0][2])
        return result


def window_for(pids):
    from ctypes import wintypes

    matches = []
    user = ctypes.windll.user32
    type_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @type_callback
    def scan(handle, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(handle, ctypes.byref(owner))
        if owner.value in pids and user.IsWindowVisible(handle) and not user.IsHungAppWindow(handle):
            title = ctypes.create_unicode_buffer(768)
            user.GetWindowTextW(handle, title, len(title))
            if "anylabeling" in title.value.casefold():
                matches.append((handle, title.value))
        return True

    user.EnumWindows(scan, 0)
    return next((match for match in matches if re.search(r"\[\d+x\d+\]", match[1])),
                matches[0] if matches else (None, ""))


def wait_for(check, timeout=7):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        value = check()
        if value:
            return value
        sleep(.015)
    return None


def key_press(hwnd, vk):
    user = ctypes.windll.user32
    scan = user.MapVirtualKeyW(vk, 0)
    user.PostMessageW(hwnd, 0x100, vk, 1 | scan << 16)
    user.PostMessageW(hwnd, 0x101, vk, 1 | scan << 16 | 0xC0000000)


def measure(catalog, executable, count, repeat):
    from qs1_studio import annotator, annotations
    from qs1_studio.core import read_json
    from qs1_studio.datasets import parse_yolo

    rows = catalog.images(limit=count)
    stages = {"size": count, "run": repeat, "probes_s": [], "popen_s": []}
    original_probe = annotator.probe_process
    original_popen = annotator.psutil.Popen

    def probe(command):
        start = perf_counter()
        try:
            return original_probe(command)
        finally:
            stages["probes_s"].append(round(perf_counter() - start, 3))

    def begin_process(*args, **kwargs):
        start = perf_counter()
        try:
            return original_popen(*args, **kwargs)
        finally:
            stages["popen_s"].append(perf_counter() - start)

    annotator.probe_process = probe
    annotator.psutil.Popen = begin_process
    updated = "reuse" in inspect.signature(annotations.prepare_session).parameters
    with Resources() as monitor:
        start = perf_counter()
        session = annotations.prepare_session(catalog, rows, **({"reuse": True} if updated else {}))
        stages["prepare_s"] = perf_counter() - start
        folder = session / "작업 이미지"
        stages["workspace_mib"] = sum(path.stat().st_size for path in folder.iterdir()) / MIB
        monitor.phase = "external"
        monitor.spawned = perf_counter()
        process = annotator.launch(catalog, executable, folder, **(
            {"prepared": read_json(session / "session.json")["performance"], "request_started": start, "bmp_only": True}
            if updated else {}))
        monitor.spawned = process.started
        monitor.pid = process.process.pid
        stages["launch_call_s"] = perf_counter() - (start + stages["prepare_s"])
        stages["launch_metadata"] = process.metadata.get("performance", {})
        stages["prepare_metadata"] = read_json(session / "session.json").get("performance", {})
        window, title = None, ""

        def title_of_process():
            try:
                pids = {process.process.pid, *(child.pid for child in process.process.children(recursive=True))}
            except psutil.Error:
                pids = {process.process.pid}
            return window_for(pids)

        def first_image():
            nonlocal window, title
            window, title = title_of_process()
            if "startup_banner_from_spawn_s" not in stages:
                logs = annotator.tail(process.log / "stderr.log", 6000) + annotator.tail(process.log / "stdout.log", 6000)
                if re.search(r"\bVersion\s+\d+\.\d+", logs):
                    stages["startup_banner_from_spawn_s"] = perf_counter() - monitor.spawned
            if window and "first_window_from_spawn_s" not in stages:
                stages["first_window_from_spawn_s"] = perf_counter() - monitor.spawned
            return window and re.search(r"\[\d+x\d+\]", title)

        try:
            if not wait_for(first_image, 90):
                raise RuntimeError(f"첫 이미지를 확인할 수 없습니다. {title} · {process.log}")
            stages["first_image_from_spawn_s"] = perf_counter() - monitor.spawned
            stages["first_image_from_request_s"] = perf_counter() - start
            stages["title"] = title
            stages["python_dll_from_spawn_s"] = monitor.python_dll_s
            modules = set()
            for pid in [process.process.pid, *(item.pid for item in process.process.children(recursive=True))]:
                try:
                    for item in psutil.Process(pid).memory_maps():
                        name = Path(item.path).name.casefold()
                        if any(key in name for key in ("nvcuda", "cudnn", "onnxruntime", "torch", "cublas")):
                            modules.add(name)
                except psutil.Error:
                    continue
            stages["inference_related_modules_at_first_image"] = sorted(modules)
            if updated:
                process.poll()
                stages["launch_metadata"] = process.metadata.get("performance", {})
            times = []
            for _ in range(5):
                before = title_of_process()[1]
                switched = perf_counter()
                key_press(window, ord("D"))
                if not wait_for(lambda: title_of_process()[1] not in {"", before}, 1.5):
                    break
                times.append(perf_counter() - switched)
            stages["switch_median_s"] = median(times) if times else None
            stages["switch_max_s"] = max(times) if times else None
            stages["switch_count"] = len(times)
            if times:
                # Move back to the seeded mixed annotation and let X-AnyLabeling save it.
                for _ in times:
                    before = title_of_process()[1]
                    key_press(window, ord("A"))
                    if not wait_for(lambda: title_of_process()[1] not in {"", before}, 1.5):
                        break
            first = read_json(session / "session.json")["images"][0]
            label = folder / Path(first["file"]).with_suffix(".json")
            # Source-configured action writes the JSON while preserving both drawn shapes.
            stamp = label.stat().st_mtime_ns
            saved = perf_counter()
            key_press(window, ord("K"))
            if wait_for(lambda: label.stat().st_mtime_ns != stamp, .65):
                stages["save_s"] = perf_counter() - saved
                saved_label = read_json(label)
                assert saved_label["imageData"] is None
                assert {shape["label"] for shape in saved_label["shapes"]} == {"불량", "laser_mark"}
            else:
                stages["save_s"] = None
        finally:
            if window:
                ctypes.windll.user32.PostMessageW(window, 0x10, 0, 0)
                wait_for(lambda: process.process.poll() is not None, 8)
    stages.update(monitor.result())
    imported = perf_counter()
    report = annotations.sync_session(catalog, session)
    stages.update(import_s=perf_counter() - imported, import_report=report)
    rows = catalog.images(limit=1)
    assert parse_yolo(rows[0]["label"], 1) == [(0, .45, .4, .18, .04)]
    assert parse_yolo(rows[0]["mark_label"], 1) == [(0, .30, .42, .08, .03)]
    annotator.probe_process = original_probe
    annotator.psutil.Popen = original_popen
    return stages


def measure_button_response(catalog, executable, sizes):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from qs1_studio.ui import StudioWindow
    from qs1_studio.ui_support import Background

    app = QApplication([])
    window = StudioWindow(catalog.root)
    window.annotation_path.setText(str(executable))
    window.annotation_mode.setCurrentIndex(window.annotation_mode.findData("expert"))
    window.nav.setCurrentRow(1)
    window.show()
    app.processEvents()
    button = window.gallery_controls["label"]
    elapsed = []
    result = {}
    started = 0.
    window.statusBar().messageChanged.connect(
        lambda text: elapsed.append((perf_counter() - started) * 1000) if "준비" in text else None)
    for size in sizes:
        elapsed.clear()
        row_ids = {row["id"] for row in catalog.images(limit=size)}
        for _ in range(5):
            window.set_bulk_gallery_selection(row_ids)
            window.statusBar().clearMessage()
            started = perf_counter()
            with patch.object(Background, "start") as launch_worker:
                QTest.mouseClick(button, Qt.LeftButton)
                assert launch_worker.call_count == 1
                if hasattr(window, "annotator_launching"):
                    QTest.mouseClick(button, Qt.LeftButton)
                    assert launch_worker.call_count == 1
                    window.annotator_launching = False
            window.background = None
        result[size] = {"median_ms": median(elapsed), "max_ms": max(elapsed), "samples": len(elapsed)}
    window.close()
    app.processEvents()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--before-source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 100, 500, 1000])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--probe-cold", action="store_true", help="Clear only the capability cache for this test fixture.")
    parser.add_argument("--response-only", action="store_true")
    args = parser.parse_args()
    if args.before_source:
        sys.path.insert(0, str(args.before_source.resolve()))
    from qs1_studio.store import Catalog

    marker = args.root / ".qs1-annotation-profile"
    if not args.response_only and (args.root / "studio.sqlite3").exists() and not marker.is_file():
        parser.error("새 시험 자료 폴더를 지정해 주세요. 이 측정은 시험 이미지의 라벨을 저장합니다.")
    catalog = Catalog(args.root)
    if args.response_only:
        data = measure_button_response(catalog, args.exe, args.sizes)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(data)
        return
    marker.touch()
    fixture(catalog, max(args.sizes))
    if args.probe_cold:
        catalog.set("annotator_capabilities", {})
    results = []
    for size in args.sizes:
        for repeat in range(1, args.repeats + 1):
            result = measure(catalog, args.exe.resolve(), size, repeat)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            results.append(result)
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
