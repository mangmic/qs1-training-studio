import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.core import StudioError, digest, png, write_json
from qs1_studio.datasets import build_dataset, import_labels, labelme, parse_yolo, split_rows, verify_dataset
from qs1_studio.inspection import Detection, QS1Inspector, Rules, activate, approve, decide, inspect, parse_detections
from qs1_studio.jobs import job_result, plan_job, recoverable, result_model
from qs1_studio.store import Catalog
from qs1_studio.worker import compare_detections, match, product_metrics
from tests.smoke_pipeline import synthetic


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="QS1-자료-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = Catalog(self.root / "목록")

    def image_file(self, name="제품.bmp"):
        image = np.zeros((50, 70, 3), dtype=np.uint8)
        image[20:35, 15:35] = 255
        path = self.root / name
        if path.suffix == ".png":
            path.write_bytes(png(image))
        else:
            ok, result = cv2.imencode(path.suffix, image)
            self.assertTrue(ok)
            path.write_bytes(result.tobytes())
        return path

    def test_import_unicode_bmp_integrity_duplicate_and_corruption(self):
        file = self.image_file()
        self.assertTrue(self.catalog.import_image(file, "bad", "제품 종류", "상단", "번호", "시료"))
        self.assertFalse(self.catalog.import_image(file, "good"))
        row, = self.catalog.images()
        self.assertEqual((row["name"], row["width"], row["height"], row["category"]), (file.name, 70, 50, "bad"))
        self.assertEqual(self.catalog.original(row).read_bytes(), file.read_bytes())
        self.assertTrue(self.catalog.counterpart(row).is_file())
        self.assertEqual(self.catalog.image_tags(), ["시료"])
        self.catalog.rename_image_tag("시료", "정면 시료")
        self.assertEqual(self.catalog.images(search="정면")[0]["image_tag"], "정면 시료")
        corrupt = self.root / "손상.tiff"
        corrupt.write_bytes(b"not a file")
        with self.assertRaises(StudioError):
            self.catalog.import_image(corrupt)
        self.catalog.delete_images([row["id"]])
        self.assertFalse(self.catalog.images())
        self.assertFalse(self.catalog.counterpart(row).exists())
        self.assertEqual(digest(self.catalog.original(row)), row["sha"])
        self.assertTrue(self.catalog.import_image(file, "good"))

    def test_yolo_validation(self):
        self.assertEqual(parse_yolo("0 .5 .5 1 1\n", 1), [(0, .5, .5, 1., 1.)])
        for broken in ("1 .5 .5 1 1", "0.0 .5 .5 1 1", "0 nan .5 1 1", "0 .5 .5 0 1",
                       "0 .2 .5 1 1", "0 .5 .5 1 1 1", "0 .5 .5 1 1\n0 .5 .5 1 1"):
            with self.subTest(broken=broken), self.assertRaises(StudioError):
                parse_yolo(broken, 1)

    def test_labelme_rectangles_and_empty_unknown(self):
        file = self.image_file("제품.png")
        self.catalog.import_image(file)
        row, = self.catalog.images()
        out = self.catalog.counterpart(row).with_suffix(".json")
        obj = {"imageWidth": 70, "imageHeight": 50, "imagePath": out.with_suffix(".png").name, "shapes": []}
        write_json(out, obj)
        self.assertEqual(import_labels(self.catalog, out.parent, "json")["updated"], 0)
        self.assertIsNone(self.catalog.images()[0]["label"])
        self.catalog.update_images([row["id"]], "bad", "", "", "")
        self.assertEqual(import_labels(self.catalog, out.parent, "json")["updated"], 1)
        self.assertIsNone(self.catalog.images()[0]["label"])
        obj["shapes"] = [{"label": "불량", "shape_type": "rectangle", "points": [[5, 8], [34, 20]]}]
        write_json(out, obj)
        self.assertEqual(len(parse_yolo(labelme(out, row, ["불량"]), 1)), 1)
        self.assertEqual(import_labels(self.catalog, out.parent, "json")["updated"], 1)
        self.assertIsNotNone(self.catalog.images()[0]["label"])
        with self.assertRaises(StudioError):
            self.catalog.set_classes(["바뀐 클래스"])

    def test_split_group_and_transitive_near_duplicate(self):
        rng = np.random.default_rng(20)
        rows = [dict(sha=f"{i:064x}", phash=bytes(rng.integers(0, 256, 8, dtype=np.uint8)).hex(), capture_group="",
                     category="good", boxes=[]) for i in range(18)]
        rows[0]["capture_group"] = rows[4]["capture_group"] = "A"
        rows[1]["phash"] = "0000000000000000"
        rows[2]["phash"] = "000000000000000f"
        rows[3]["phash"] = "00000000000000ff"
        rows[3]["capture_group"] = "a"
        result = split_rows(rows, seed=25)
        found = {r["sha"]: part for part, samples in result.items() for r in samples}
        self.assertEqual(len(set(found[rows[i]["sha"]] for i in range(5))), 1)
        self.assertEqual(result, split_rows(reversed(rows), seed=25))
        self.assertEqual(set(result), {"train", "val", "test"})

    def test_dataset_snapshot_integrity_and_missing_label(self):
        file = self.image_file()
        self.catalog.import_image(file)
        with self.assertRaisesRegex(StudioError, "라벨이 없"):
            build_dataset(self.catalog)
        catalog = Catalog(self.root / "다른 작업")
        root = synthetic(catalog, self.root)
        manifest = verify_dataset(root)
        self.assertEqual(manifest["counts"], {"train": 42, "val": 12, "test": 6})
        self.assertEqual(catalog.datasets()[0]["version"], root.name)
        (root / manifest["samples"][0]["label"]).write_text("5 0 0 0 0")
        with self.assertRaises(StudioError):
            verify_dataset(root)

    def test_settings_persist(self):
        self.catalog.set("annotator", "C:/사용자/도구/X-AnyLabeling.exe")
        self.catalog.set("output", str(self.root / "결과"))
        loaded = Catalog(self.catalog.root)
        self.assertEqual(loaded.setting("annotator"), "C:/사용자/도구/X-AnyLabeling.exe")
        self.assertEqual(loaded.setting("output"), str(self.root / "결과"))

    def test_model_catalog_approval_and_failure_default(self):
        path = self.root / "모델.pt"
        path.write_bytes(b"fixture")
        first = self.catalog.register_model(path, "시험", "yolo26n")
        self.assertEqual(first, self.catalog.register_model(path, "중복", "yolo26n"))
        self.assertEqual(self.catalog.model(first)["sha"], digest(path))
        with self.assertRaises(StudioError):
            approve(self.catalog, first)
        with self.assertRaises(StudioError):
            activate(self.catalog, first)
        with self.assertLogs(level="ERROR"):
            self.assertEqual(QS1Inspector(self.catalog.root).run(camera_error="연결 끊김")["status"], "ERROR")
            self.assertEqual(QS1Inspector(self.catalog.root).run()["status"], "ERROR")
        with self.catalog.db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM inspections WHERE status='ERROR'").fetchone()[0], 2)
        self.catalog.remove_model(first)
        self.assertFalse(self.catalog.models())

    def test_detection_parser_rules_and_roi(self):
        classes = ["이물", "나사"]
        rows = [[10, 15, 20, 30, .7, 1], [6, 10, 12, 20, .2, 0]]
        parsed = parse_detections(rows, classes, 80, 50, .3)
        self.assertEqual(parsed, [Detection(1, "나사", .7, (10., 15., 20., 30.))])
        with self.assertRaises(StudioError):
            parse_detections([[0, 0, 1, 1, .7, 2]], classes, 50, 50, .3)
        with self.assertRaises(StudioError):
            parse_detections([[0, 0, 1, 1, float("nan"), 0]], classes, 50, 50, .3)
        rules = Rules(["이물"], {"나사": 1}, .3, [.1, .2, .9, .8])
        rules.validate(classes)
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        result = inspect(lambda source, conf: parsed, image, rules)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["detections"][0]["box"], (20., 25., 30., 40.))
        self.assertEqual(decide([], rules)[0], "NG")
        self.assertEqual(decide(None, rules)[0], "ERROR")
        self.assertEqual(decide([Detection(0, "이물", .8, (1, 1, 2, 2)), *parsed], rules)[0], "NG")
        with self.assertRaises(StudioError):
            inspect(lambda *_: [], None, rules)

    def test_object_matching_and_product_metrics(self):
        truth = dict(class_id=0, box=(0, 0, 10, 10))
        a, b = {**truth, "score": .8}, {**truth, "score": .6}
        self.assertTrue(compare_detections([a, b], [b, a])["passed"])
        self.assertFalse(compare_detections([a, b], [a, a])["passed"])
        pairs, missed = match([a, b], [truth])
        self.assertEqual((len(pairs), missed), (1, []))
        images = [
            {"group": "양품 A", "category": "good", "status": "OK", "ms": 4},
            {"group": "양품 a", "category": "good", "status": "NG", "ms": 5},
            {"group": "", "category": "bad", "status": "OK", "ms": 6},
            {"group": "", "category": "unknown", "status": "NG", "ms": 4},
        ]
        result = product_metrics(images)
        self.assertEqual((result["total"], result["false_reject"], result["escape"], result["unknown"]), (3, 1, 1, 1))
        self.assertEqual((result["false_reject_rate"], result["escape_rate"]), (1., 1.))

    def test_worker_stops_and_invalid_plan_fails(self):
        config = self.root / "울트라리틱스" / "Ultralytics"
        config.mkdir(parents=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "YOLO_CONFIG_DIR": str(config.parent)}
        stopped = plan_job(self.root / "중단", "train", options={})
        (stopped / "stop").touch()
        failed = plan_job(self.root / "실패", "train",
                          options={"dataset": str(self.root / "제거된 자료"), "manifest_sha": "invalid"})
        for folder, code, state in [(stopped, 2, "stopped"), (failed, 1, "failed")]:
            with self.subTest(state=state):
                run = subprocess.run([sys.executable, "-m", "qs1_studio.worker", str(folder)], env=env,
                                     capture_output=True, encoding="utf-8", timeout=60)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)
                self.assertEqual(job_result(folder)["state"], state)
                self.assertIn("@QS1@", run.stdout)
                with self.assertRaises(StudioError):
                    result_model(self.catalog, folder)
        (stopped / "recovery.pt").touch()
        self.assertEqual([folder for folder, _ in recoverable(self.root)], [stopped])
