import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from onnx import TensorProto, helper

from qs1_studio.annotations import prepare_session, sync_session
from qs1_studio.comparison_eval import score_variant, variants
from qs1_studio.comparison_metrics import Thresholds
from qs1_studio.core import StudioError, atomic_write, digest, png, read_json, write_json
from qs1_studio.datasets import import_labels, parse_yolo
from qs1_studio.inspection import Detection, QS1Inspector, activate, approve
from qs1_studio.marking import (MARK_CLASS, MarkPolicy, final_inspection, inspect_mark, mark_policy_key,
                                marking_annotation, product_quality)
from qs1_studio.marking_data import build_mark_dataset, crop_label, verify_mark_dataset
from qs1_studio.marking_eval import CASE_NAMES, bind_mark_test
from qs1_studio.recipes import activate_recipe, export_recipe, recipes, save_recipe
from qs1_studio.store import Catalog


class Detector:
    classes = [MARK_CLASS]

    def __init__(self, *detections):
        self.detections = detections

    def __call__(self, crop, floor):
        self.shape = crop.shape
        return [hit for hit in self.detections if hit.score > floor]


def onnx_fixture(path, *, marking):
    # Exercise ONNX Runtime with real preprocessed tensors. Brightness drives the marking fixture.
    constants = [("first", [1, 1, 4], [20., 30., 92., 51.]), ("class", [1, 1, 1], [0.])]
    initializers = [helper.make_tensor(name, TensorProto.FLOAT, shape, values) for name, shape, values in constants]
    nodes = []
    if marking:
        initializers.append(helper.make_tensor("shape", TensorProto.INT64, [3], [1, 1, 1]))
        nodes.extend([helper.make_node("ReduceMean", ["pixels"], ["mean"], keepdims=0),
                      helper.make_node("Reshape", ["mean", "shape"], ["score"])])
    else:
        initializers.append(helper.make_tensor("score", TensorProto.FLOAT, [1, 1, 1], [0.]))
    nodes.append(helper.make_node("Concat", ["first", "score", "class"], ["prediction"], axis=2))
    graph = helper.make_graph(nodes, "marking" if marking else "appearance",
        [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 3, 128, 128])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 1, 6])], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    atomic_write(path, model.SerializeToString())


class MarkingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = Catalog(self.root / "Studio")

    def image(self, index, **meta):
        rng = np.random.default_rng(index)
        pixels = rng.integers(30, 200, (10, 12, 3), dtype=np.uint8)
        image = cv2.resize(pixels, (160, 100))
        path = self.root / "입력" / f"마킹-{index}.png"
        atomic_write(path, png(image))
        self.assertTrue(self.catalog.import_image(path, product="QS1", product_id=f"표본-{index}", **meta))
        return path

    def test_marking_metadata_filters_preserve_appearance(self):
        self.image(1, category="good")
        self.image(2, category="bad")
        self.image(3, category="unknown")
        rows = self.catalog.images()
        self.catalog.set_labels({rows[0]["id"]: "", rows[1]["id"]: "0 .3 .3 .2 .1\n"})
        self.catalog.patch_images([rows[0]["id"], rows[1]["id"]], {"mark_status": "absent"})
        absent = self.catalog.images(marking="absent")
        self.assertEqual([row["category"] for row in absent], ["good", "bad"])
        self.assertEqual([row["label"] for row in absent], ["", "0 .3 .3 .2 .1\n"])
        self.assertEqual([row["mark_label"] for row in absent], ["", ""])
        self.assertEqual([product_quality(row) for row in absent], ["NG", "NG"])
        self.assertEqual(len(self.catalog.images(marking="ready")), 2)
        self.assertEqual(len(self.catalog.images(marking="pending")), 1)
        self.catalog.patch_images([rows[0]["id"]], {"mark_status": "present", "mark_text": "P3323"})
        row, = self.catalog.images(marking="present")
        self.assertIsNone(row["mark_label"])
        self.assertEqual(product_quality(row), "OK")
        self.assertEqual(marking_annotation(row), "마킹 라벨링 필요")
        self.assertEqual(self.catalog.images(marking="unknown")[0]["mark_status"], "unknown")

    def test_migration_preserves_existing_appearance_and_active_setting(self):
        root = self.root / "구버전"
        root.mkdir()
        with closing(sqlite3.connect(root / "studio.sqlite3")) as db:
            db.executescript("""
                CREATE TABLE images (id INTEGER PRIMARY KEY, category TEXT, label TEXT);
                INSERT INTO images VALUES (3,'good','');
                CREATE TABLE models (id TEXT PRIMARY KEY, path TEXT, sha TEXT, approved INTEGER);
                INSERT INTO models VALUES ('previous','model.pt','saved-sha',1);
                CREATE TABLE settings (key TEXT PRIMARY KEY,value TEXT);
                INSERT INTO settings VALUES ('production','"previous"');
            """)
            db.commit()
        migrated = Catalog(root)
        with migrated.db() as db:
            row = db.execute("SELECT category,label,mark_status,mark_label FROM images").fetchone()
            self.assertEqual(tuple(row), ("good", "", "unknown", None))
        self.assertEqual(migrated.model("previous")["kind"], "appearance")
        self.assertEqual(migrated.model("previous")["sha"], "saved-sha")
        self.assertEqual(migrated.setting("production"), "previous")
        backups = list((root / "백업").glob("*.sqlite3"))
        self.assertEqual(len(backups), 1)
        Catalog(root)
        self.assertEqual(len(list((root / "백업").glob("*.sqlite3"))), 1)
        with closing(sqlite3.connect(backups[0])) as db:
            self.assertNotIn("mark_status", [col[1] for col in db.execute("PRAGMA table_info(images)")])

    def test_mixed_json_and_txt_separate_validation_states(self):
        source = self.image(1, category="bad")
        row, = self.catalog.images()
        defect = {"label": "불량", "shape_type": "rectangle", "points": [[15, 15], [30, 27]]}
        mark = {"label": MARK_CLASS, "shape_type": "rectangle", "points": [[50, 35], [100, 62]]}
        label = source.with_suffix(".json")
        document = {"imagePath": source.name, "imageWidth": 160, "imageHeight": 100, "shapes": [defect, mark]}
        write_json(label, document)
        self.assertEqual(import_labels(self.catalog, source.parent, "json")["errors"], [])
        result, = self.catalog.images()
        self.assertEqual(parse_yolo(result["label"], 1)[0][0], 0)
        self.assertEqual(parse_yolo(result["mark_label"], 1)[0][0], 0)
        self.assertEqual(result["mark_status"], "present")
        saved = result["mark_label"]
        write_json(label, {**document, "shapes": [defect, {**mark, "points": [[1, 1], [1, 20]]}]})
        self.assertTrue(import_labels(self.catalog, source.parent, "json")["errors"])
        result, = self.catalog.images()
        self.assertTrue(result["mark_error"])
        self.assertEqual((result["mark_label"], result["label_error"]), (saved, ""))
        atomic_write(source.with_suffix(".txt"), b"1 .45 .55 .40 .20\n")
        self.assertEqual(import_labels(self.catalog, source.parent, "yolo")["errors"], [])
        result, = self.catalog.images()
        self.assertEqual(result["label"].split()[0], "0")
        self.assertEqual(result["mark_error"], "")
        self.assertNotEqual(result["mark_label"], saved)
        self.assertEqual(self.catalog.annotation_classes(), ["불량", MARK_CLASS])
        self.assertEqual(row["label"], None)

    def test_vertical_defaults_and_import_validation_for_configured_roi(self):
        self.assertEqual(MarkPolicy().orientation, "vertical")
        self.assertEqual(MarkPolicy.from_config({}, "  qs1 ").orientation, "vertical")
        self.assertEqual(MarkPolicy.from_config({}, "다른 제품").orientation, "auto")
        self.assertEqual(MarkPolicy.from_config({}, legacy=True).orientation, "horizontal")
        for direction in ("vertical", "horizontal", "auto"):
            policy = MarkPolicy(roi=(.35, .1, .63, .9), orientation=direction)
            self.assertEqual(MarkPolicy.from_config(policy.config()).orientation, direction)
        source = self.image(9)
        draft = MarkPolicy(roi=(.35, .1, .63, .9))
        self.catalog.set(mark_policy_key("QS1"), draft.config())
        label = source.with_suffix(".txt")
        atomic_write(label, b"1 .5 .5 .08 .55\n")
        self.assertEqual(import_labels(self.catalog, source.parent, "yolo")["updated"], 1)
        row, = self.catalog.images()
        self.assertEqual(parse_yolo(row["mark_label"], 1), [(0, .5, .5, .08, .55)])
        label.write_bytes(b"1 .8 .5 .08 .55\n")
        self.assertEqual(import_labels(self.catalog, source.parent, "yolo")["updated"], 0)
        preview, = self.catalog.images()
        self.assertEqual(preview["mark_label"], row["mark_label"])
        self.assertIn("검사 영역", preview["mark_error"])
        self.catalog.patch_images([row["id"]], {"mark_cases": "wrong_position"})
        self.assertEqual(import_labels(self.catalog, source.parent, "yolo")["updated"], 1)
        self.assertEqual(self.catalog.images()[0]["mark_error"], "")

    def test_vertical_ocr_and_inference_keep_original_box_coordinates(self):
        image = np.zeros((200, 160, 3), dtype=np.uint8)
        detector = Detector(Detection(0, MARK_CLASS, .9, (5, 15, 21, 115)))
        direction = MarkPolicy(roi=(.25, .1, .55, .9), ocr_path="tesseract.exe", ocr_texts=("P0128", "P0357"))
        shapes = []

        def recognize(patch, _):
            shapes.append(patch.shape[:2])
            return "P\n0\n3\n5\n7" if len(shapes) == 3 else ""

        result = inspect_mark(detector, image, direction, reader=recognize)
        self.assertEqual(detector.shape, (160, 48, 3))
        self.assertEqual(shapes, [(16, 100), (16, 100), (100, 16)])
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["text"], "P0357")
        self.assertEqual(result["detections"][0]["box"], (45, 35, 61, 135))
        for orientation, first_crop in (("horizontal", (100, 16)), ("auto", (16, 100))):
            selected = MarkPolicy.from_config({**direction.config(), "orientation": orientation})
            shapes.clear()

            def read_first(patch, _):
                shapes.append(patch.shape[:2])
                return "P0128"

            self.assertEqual(inspect_mark(detector, image, selected, reader=read_first)["status"], "OK")
            self.assertEqual(shapes, [first_crop])

    def test_session_preserves_mark_truth_when_shape_or_file_is_missing(self):
        source = self.image(42, category="good")
        self.catalog.verify_background([self.catalog.images()[0]["id"]])
        session = prepare_session(self.catalog, self.catalog.images())
        manifest = read_json(session / "session.json")
        label = session / "작업 이미지" / Path(manifest["images"][0]["file"]).with_suffix(".json")
        document = read_json(label)
        shape = {"label": MARK_CLASS, "shape_type": "rectangle", "points": [[45, 20], [105, 35]]}
        write_json(label, {**document, "shapes": [shape]})
        self.assertEqual(sync_session(self.catalog, session)["updated"], 1)
        label.unlink()
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)
        self.assertEqual(self.catalog.images()[0]["mark_status"], "present")
        write_json(label, document)
        sync_session(self.catalog, session)
        row, = self.catalog.images()
        self.assertEqual((row["category"], row["label"], row["mark_status"], row["mark_label"]),
                         ("good", "", "unknown", None))
        self.assertFalse(source.with_suffix(".json").exists())

    def test_mark_dataset_selects_both_appearances_and_verified_negatives(self):
        for index in range(48):
            path = self.image(index, category="bad" if index % 4 in {1, 2} else "good",
                              mark_status="present" if index % 2 == 0 else "absent")
            if index % 2 == 0:
                atomic_write(path.with_suffix(".txt"), b"1 .5 .5 .4 .2\n")
        self.image(109, category="good")
        self.assertEqual(import_labels(self.catalog, self.root / "입력", "yolo")["updated"], 24)
        path = build_mark_dataset(self.catalog, "QS1", MarkPolicy(roi=(.25, .25, .75, .75)), (60, 20, 20))
        manifest = verify_mark_dataset(path, frames=("train", "val", "test"))
        self.assertEqual(manifest["config"]["names"], [MARK_CLASS])
        self.assertEqual(len(manifest["excluded"]), 1)
        for split in manifest["counts"]:
            samples = [row for row in manifest["samples"] if row["split"] == split]
            self.assertEqual({row["expected_mark"] for row in samples}, {True, False})
            self.assertEqual({row["category"] for row in samples}, {"bad", "good"})
            for row in samples:
                actual = (path / row["label"]).read_text(encoding="utf-8")
                self.assertEqual(parse_yolo(actual, 1), [(0, .5, .5, .8, .4)] if row["expected_mark"] else [])
        sample = manifest["samples"][0]
        (path / sample["frame"]).write_bytes(b"changed")
        with self.assertRaises(StudioError):
            verify_mark_dataset(path, frames=(sample["split"],))
        with self.catalog.db() as db:
            db.execute("INSERT INTO comparison_test_samples VALUES (?,?)", ("원본:" + sample["sha"], "old"))
        rebuilt = build_mark_dataset(self.catalog, "QS1", MarkPolicy(roi=(.25, .25, .75, .75)), (60, 20, 20))
        current = verify_mark_dataset(rebuilt)
        self.assertNotIn(sample["sha"], {row["sha"] for row in current["samples"]})
        self.assertIn(sample["name"], {row["name"] for row in current["excluded"]})
        self.assertTrue(self.catalog.original(self.catalog.images()[0]).exists())

    def test_roi_position_uncertainty_and_optional_ocr(self):
        image = np.zeros((120, 200, 3), dtype=np.uint8)
        good = Detection(0, MARK_CLASS, .9, (10, 8, 50, 18))
        wrong = Detection(0, MARK_CLASS, .7, (60, 8, 90, 18))
        low = Detection(0, MARK_CLASS, .2, (10, 8, 50, 18))
        region = (.25, .25, .75, .75)
        policy = MarkPolicy(roi=region, valid_region=(.25, .25, .56, .70))
        detector = Detector(good, wrong)
        result = inspect_mark(detector, image, policy)
        self.assertEqual(detector.shape, (60, 100, 3))
        self.assertEqual(result["roi"], [50, 30, 150, 90])
        self.assertEqual(result["detections"][0]["box"], (60, 38, 100, 48))
        self.assertEqual([entry["valid"] for entry in result["detections"]], [True, False])
        self.assertEqual(result["status"], "OK")
        self.assertEqual(inspect_mark(Detector(wrong), image, policy)["reasons"], ["레이저 마킹 위치 불량"])
        self.assertEqual(inspect_mark(Detector(), image, policy)["reasons"], ["레이저 마킹 누락"])
        self.assertEqual(inspect_mark(Detector(low), image, policy)["status"], "REVIEW")
        self.assertEqual(inspect_mark(Detector(low), image, MarkPolicy(roi=region, uncertain="NG"))["status"], "NG")
        self.assertEqual(crop_label((0, .5, .5, .25, .25), 200, 120, result["roi"]), [(0, .5, .5, .5, .5)])
        for value, expected in (("P3321", "OK"), ("P3323", "OK"), ("Z0000", "NG")):
            ocr = MarkPolicy(roi=region, ocr_path="tesseract.exe", ocr_texts=("P3321", "P3323"))
            self.assertEqual(inspect_mark(Detector(good), image, ocr, reader=lambda *_: value)["status"], expected)
        with self.assertRaises(StudioError):
            inspect_mark(Detector(), image, MarkPolicy(roi=(0., 0., .01, .02)))
        with self.assertRaises(StudioError):
            inspect_mark(None, image, MarkPolicy())

    def test_final_and_all_comparison_strategies_block_missing(self):
        def result(status):
            return {"status": status, "reasons": []}

        for appearance, marking, final in (("OK", "OK", "OK"), ("OK", "NG", "NG"), ("NG", "OK", "NG"),
                                           ("NG", "NG", "NG"), ("OK", "REVIEW", "REVIEW"),
                                           ("REVIEW", "OK", "REVIEW"), ("NG", "ERROR", "ERROR")):
            self.assertEqual(final_inspection(result(appearance), result(marking))["status"], final)
        truth = {"category": "good", "name": "fixture", "path": "fixture", "truth": [], "product_id": "",
                 "sha": "x", "defect_types": []}
        by_stage = {key: {"x": {"error": None, "ms": 1, "value": value}}
                    for key, value in (("A", []), ("B-50", []), ("C", .2))}
        mark = {"x": {"status": "NG", "expected_mark": False, "ms": 1, "detections": [],
                      "reasons": ["레이저 마킹 누락"]}}
        for variant in variants(by_stage, 50).values():
            report = score_variant([truth], by_stage, variant, Thresholds(), markings=mark)
            self.assertEqual(report["images"][0]["appearance_status"], "OK")
            self.assertEqual(report["images"][0]["status"], "NG")
            self.assertEqual(report["handled"]["matrix"]["bad"]["NG"], 1)

    def register(self, key, *, marking=False, do_freeze=True, legacy=False):
        pt = self.root / f"{key}.pt"
        atomic_write(pt, key.encode())
        path = self.root / f"{key}.onnx"
        onnx_fixture(path, marking=marking)
        catalog = self.catalog
        model_id = catalog.register_model(pt, key, "yolo26n", parameters={"manifest_sha": "data-sha"},
                                          kind="marking" if marking else "appearance")
        exported = {"path": str(path), "sha": digest(path), "model_sha": digest(pt), "passed": True,
                    "classes": [MARK_CLASS if marking else "불량"], "imgsz": 128, "manifest_sha": "data-sha",
                    "split": "val" if marking else "test"}
        catalog.update_evidence(model_id, "export", exported)
        if marking:
            policy = MarkPolicy().config()
            if legacy:
                policy.pop("orientation")
            spec = {"model_sha": digest(pt), "onnx_sha": digest(path), "manifest_sha": "data-sha", "product": "QS1",
                    "policy": policy, "minimum_recall": .95}
            val = {"split": "val", "rule_parity": True, "spec": spec}
            catalog.update_evidence(model_id, "validation", val)
            if do_freeze:
                bind_mark_test(catalog, catalog.model(model_id), val, [])
            catalog.update_evidence(model_id, "test", {"split": "test", "qualified": True, "spec": spec,
                                                      "metrics": {"count": 15}, "cases": dict.fromkeys(CASE_NAMES, 1)})
        else:
            catalog.update_evidence(model_id, "test", {"qualified": True, "rule_parity": True, "provider": "onnx",
                "model_sha": digest(pt), "onnx_sha": digest(path), "manifest_sha": "data-sha",
                "rules": {"reject": ["불량"], "confidence": .25}})
        return model_id

    def test_production_version_rollback_and_real_onnx_bundle(self):
        app = self.register("외관")
        approve(self.catalog, app)
        activate(self.catalog, app)
        with patch("qs1_studio.inspection.logging.exception"):
            self.assertEqual(QS1Inspector(self.catalog.root).run()["status"], "ERROR")
        with self.assertRaises(StudioError):
            save_recipe(self.catalog, "QS1", app)
        with self.assertRaises(StudioError):
            save_recipe(self.catalog, "QS1", app, enabled=False)
        mark = self.register("마킹", marking=True, legacy=True)
        with self.assertRaises(StudioError):
            self.catalog.update_evidence(mark, "validation", {})
        approve(self.catalog, mark)
        first = save_recipe(self.catalog, "QS1", app, mark)
        with self.catalog.db() as db:
            stored = json.loads(db.execute("SELECT config FROM recipes WHERE id=?", (first,)).fetchone()[0])
            stored["policy"].pop("orientation")
            db.execute("UPDATE recipes SET config=? WHERE id=?", (json.dumps(stored), first))
        new_mark = self.register("마킹 v2", marking=True)
        approve(self.catalog, new_mark)
        second = save_recipe(self.catalog, "QS1", app, new_mark)
        activate_recipe(self.catalog, second)
        inspector = QS1Inspector(self.catalog.root)
        missing, present = (np.full((128, 128, 3), value, dtype=np.uint8) for value in (0, 255))
        for frame, expected in ((missing, "NG"), (present, "OK")):
            result = inspector.run(frame)
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["appearance"]["status"], "OK")
            self.assertEqual(result["recipe"], second)
            self.assertEqual(result["marking"]["orientation"], "vertical")
        activate_recipe(self.catalog, first)
        self.assertEqual(inspector.run(missing)["recipe"], first)
        self.assertEqual(inspector.run(present)["marking"]["orientation"], "horizontal")
        self.assertEqual([row["id"] for row in recipes(self.catalog, "QS1")], [second, first])
        self.assertTrue(Path(self.catalog.model(new_mark)["path"]).is_file())
        with self.assertRaises(StudioError):
            self.catalog.remove_model(new_mark)
        bundle = export_recipe(self.catalog, first, self.root)
        bundled = QS1Inspector(self.root / "이력", bundle=bundle)
        self.assertEqual(bundled.run(missing)["status"], "NG")
        self.assertEqual(bundled.run(present)["status"], "OK")
        with self.assertRaises(StudioError):
            export_recipe(self.catalog, first, self.root)
        config = read_json(bundle / "recipe.json")
        write_json(bundle / "recipe.json", {**config, "product": "changed"})
        with patch("qs1_studio.inspection.logging.exception"):
            self.assertEqual(QS1Inspector(self.root / "이력", bundle=bundle).run(present)["status"], "ERROR")
        write_json(bundle / "recipe.json", config)
        (bundle / "marking.onnx").write_bytes(b"changed")
        with patch("qs1_studio.inspection.logging.exception"):
            self.assertEqual(QS1Inspector(self.root / "이력", bundle=bundle).run(present)["status"], "ERROR")
        other = save_recipe(self.catalog, "Other", app, enabled=False)
        activate_recipe(self.catalog, other)
        self.assertEqual(QS1Inspector(self.catalog.root, recipe="Other").run(missing)["status"], "OK")

    def test_marking_model_cannot_be_approved_before_freeze(self):
        model = self.register("마킹 미고정", marking=True, do_freeze=False)
        with self.assertRaises(StudioError):
            approve(self.catalog, model)

    def test_fixed_test_cannot_be_reused_across_marking_versions(self):
        first = self.register("마킹 독립시험", marking=True, do_freeze=False)
        second = self.register("마킹 후속 버전", marking=True, do_freeze=False)
        sample = {"sha": "frame-a", "image_sha": "pixels-a", "product_id": "실제 제품", "split": "test"}
        record = self.catalog.model(first)
        val = json.loads(record["validation"])
        bind_mark_test(self.catalog, record, val, [sample])
        bind_mark_test(self.catalog, record, val, [sample])
        with self.assertRaises(StudioError):
            bind_mark_test(self.catalog, record, {**val, "spec": {**val["spec"], "minimum_recall": .5}}, [sample])
        other = self.catalog.model(second)
        with self.assertRaises(StudioError):
            bind_mark_test(self.catalog, other, json.loads(other["validation"]),
                           [{**sample, "sha": "frame-b", "image_sha": "pixels-b"}])


if __name__ == "__main__":
    unittest.main()
