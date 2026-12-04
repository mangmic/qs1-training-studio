import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.annotations import sync_session
from qs1_studio.comparison_data import sample_keys
from qs1_studio.core import StudioError, digest, image_load, read_json, write_json
from qs1_studio.classes import is_mark, resolve
from qs1_studio.datasets import build_dataset, import_labels, labelme, parse_yolo, verify_dataset
from qs1_studio.geometry import crop_image, lift_box, project_box, validate_roi
from qs1_studio.inspection import approve
from qs1_studio.label_review import save_review
from qs1_studio.marking_data import build_mark_dataset, verify_mark_dataset
from qs1_studio.marking_eval import appearance_frame
from qs1_studio.marking import MarkPolicy
from qs1_studio.store import Catalog
from qs1_studio.view_annotation import prepare_roi_session
from qs1_studio.view_export import export_view_recipe
from qs1_studio.view_inspection import ViewInspector, aggregate
from qs1_studio.view_recipes import (assign_capture, assigned_samples, assignments, get_view_recipe, save_roi_label,
                                     save_view_recipe, validate_view_recipe)
import tests.test_marking as fixtures


def capture(name, slot, view, size, region, mark=None):
    return {"capture": name, "slot": slot, "view": view, "size": list(size), "product_roi": list(region),
            "mark_roi": list(mark) if mark else None, "appearance": True, "marking": mark is not None, "required": True,
            "mode": "B", "appearance_conf": .25, "mark_conf": .25}


def recipe(*captures):
    return {"product": "QS1", "views": [{"id": "front", "name": "정면", "enabled": True},
                                       {"id": "side", "name": "좌측면", "enabled": True}],
            "captures": list(captures)}


class ViewPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="QS1 검사 엣지 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = Catalog(self.root / "검사 자료")

    def bmp(self, index, size, category="bad", **metadata):
        w, h = size
        coarse = np.random.default_rng(index).integers(0, 255, (17, 17, 3), np.uint8)
        frame = cv2.resize(coarse, (w, h))
        path = self.root / f"시편 {index}.bmp"
        path.write_bytes(cv2.imencode(".bmp", frame)[1].tobytes())
        self.assertTrue(self.catalog.import_image(path, category, "QS1", **metadata))
        return path

    def test_korean_class_ids_normalization_utf8_and_marking_alias(self):
        names = ["납볼", "스크래치", "이물", "단자변색", "찍힘", "단자불량"]
        self.catalog.set_classes(names)
        records = self.catalog.class_records()
        ids = [row["id"] for row in records]
        self.assertEqual([resolve(name, records)["id"] for name in names], ids)
        self.catalog.update_class(ids[3], name="단자 변색", english="terminal_discoloration")
        self.assertEqual(resolve(" 단자변색 ", self.catalog.class_records())["id"], ids[3])
        self.assertEqual(resolve("terminal_discoloration", self.catalog.class_records())["id"], ids[3])
        self.assertTrue(is_mark(" 레이저　마킹 "))
        mark = resolve("레이저 마킹", self.catalog.class_records())
        self.assertEqual((mark["id"], mark["name"]), ("laser_mark", "laser_mark"))
        with self.assertRaises(StudioError):
            self.catalog.set_classes(["스크래치", "스크래치 ", *names[2:]])
        path = self.bmp(7, (256, 256))
        annotations = path.with_suffix(".json")
        points = [
            {"label": name, "shape_type": "polygon", "points": [[5+i*35, 6], [25+i*35, 8],
             [22+i*35, 28], [8+i*35, 26]]} for i, name in enumerate(names)
        ]
        points.append({"label": "레이저 마킹", "shape_type": "polygon",
                       "points": [[230, 20], [240, 20], [238, 190], [228, 190]]})
        raw = {"imagePath": path.name, "imageWidth": 256, "imageHeight": 256, "shapes": points}
        write_json(annotations, raw)
        report = import_labels(self.catalog, self.root, "json")
        self.assertFalse(report["errors"])
        self.assertEqual(read_json(annotations)["shapes"], points)
        row, = self.catalog.images()
        self.assertEqual(row["mark_status"], "present")
        self.assertEqual(row["category"], "bad")
        boxes = parse_yolo(row["label"], len(names))
        self.assertEqual(len(boxes), 6)
        self.assertEqual([names[box[0]] for box in boxes], names)
        self.assertEqual([item["class_id"] for item in __import__("json").loads(row["geometry"])], ids)
        self.assertEqual([item["name"] for item in __import__("json").loads(row["geometry"])],
                         ["납볼", "스크래치", "이물", "단자 변색", "찍힘", "단자불량"])
        second = self.bmp(8, (256, 256))
        write_json(second.with_suffix(".json"), raw | {"imagePath": second.name})
        report = import_labels(self.catalog, self.root, "json")
        self.assertFalse(report["errors"])
        data = build_dataset(self.catalog, task="detect", ratios=(50, 50, 0))
        dataset = read_json(data / "manifest.json")
        display_names = ["납볼", "스크래치", "이물", "단자 변색", "찍힘", "단자불량"]
        self.assertEqual(dataset["config"]["names"], display_names)
        sample = dataset["samples"][0]
        self.assertEqual((data / sample["label"]).read_text(encoding="utf-8").count("\n"), 6)
        self.assertEqual(row["mark_label"].split()[0], "0")

    def test_horizontal_vertical_and_specific_shape_errors(self):
        row = {"width": 2048, "height": 2048}
        def shape(kind, points, label="불량"):
            return {"shape_type": kind, "points": points, "label": label}

        def parse(*entries):
            return parse_yolo(labelme(None, row, ["불량", "laser_mark"],
                                      obj={"imageWidth": 2048, "imageHeight": 2048, "shapes": entries}), 2)

        both = parse(shape("rectangle", [[25, 25], [120, 45]]),
            shape("rectangle", [[125, 85], [115, 25], [115, 85], [125, 25]], "laser_mark"))
        self.assertGreater(both[0][3], both[0][4])
        self.assertGreater(both[1][4], both[1][3])
        for entry, message in (
                (shape("rotation", [[40, 25], [51, 51], [44, 64], [33, 38]]), "회전된 직사각형 라벨"),
                (shape("rectangle", [[40, 25], [51, 51], [44, 64], [33, 38]]), "회전된 직사각형 라벨"),
                (shape("rectangle", [[0, 10], [10, 15]], "새 결함"), "미등록 클래스: 새 결함"),
                (shape("rectangle", [[4, 4], [4, 90]]), "잘못된 라벨 좌표"),
                (shape("rectangle", [[1, 1], [10, 2049]]), "이미지 영역을 벗어난 라벨"),
                (shape("circle", [[1, 1], [10, 40]]), "지원하지 않는 라벨 형식: circle")):
            with self.subTest(entry=entry), self.assertRaisesRegex(StudioError, message):
                parse(entry)

    def test_mixed_import_preserves_polygon_and_reimports_after_class_registration(self):
        path = self.bmp(1, (2048, 2048))
        label = path.with_suffix(".json")
        poly = {"shape_type": "polygon", "points": [[400, 600], [440, 570], [480, 600], [435, 650]],
                "label": "단자변색"}
        app = {"shape_type": "rectangle", "points": [[21, 54], [120, 80]], "label": "불량"}
        mark = {"shape_type": "rectangle", "points": [[900, 400], [930, 800]], "label": "laser_mark"}
        write_json(label, {"imagePath": path.name, "imageWidth": 2048, "imageHeight": 2048, "shapes": [app, poly, mark]})
        original = digest(label)
        report = import_labels(self.catalog, self.root, "json")
        self.assertEqual(report["updated"], 1)
        self.assertIn("미등록 클래스: 단자변색", report["errors"][0])
        row, = self.catalog.images()
        self.assertEqual((len(parse_yolo(row["label"], 1)), row["mark_status"]), (1, "present"))
        request = report["reviews"][0]
        self.catalog.set_classes(["불량", "단자변색"])
        self.assertEqual(import_labels(self.catalog, self.root, "json")["errors"], [])
        self.assertEqual(digest(label), original)
        self.assertEqual(len(import_labels(self.catalog, self.root, "json").get("reviews", [])), 0)
        self.assertEqual(len(parse_yolo(self.catalog.images()[0]["label"], 2)), 2)
        self.assertEqual(read_json(label)["shapes"][1], poly)
        label.write_bytes(b"{")
        self.assertIn("JSON 파일 읽기 실패", import_labels(self.catalog, self.root, "json")["errors"][0])

    def test_mapping_to_marking_clears_its_previous_appearance_error(self):
        path = self.bmp(1, (256, 256))
        label = path.with_suffix(".json")
        self.catalog.set_labels({self.catalog.images()[0]["id"]: "0 .2 .2 .1 .1\n"})
        write_json(label, {"imagePath": path.name, "imageWidth": 256, "imageHeight": 256, "shapes": [
            {"shape_type": "rectangle", "points": [[100, 32], [112, 128]], "label": "레이저 각인"}]})
        before = digest(label)
        report = import_labels(self.catalog, self.root, "json")
        self.assertIn("미등록 클래스: 레이저 각인", report["errors"][0])
        save_review(self.catalog, report["reviews"][0], "laser_mark", confirmed=True)
        self.assertEqual(import_labels(self.catalog, self.root, "json")["errors"], [])
        row, = self.catalog.images()
        self.assertEqual((row["label_error"], row["mark_status"], row["label"]), ("", "present", "0 .2 .2 .1 .1\n"))
        self.assertEqual(before, digest(label))

    def test_bulk_dual_slot_annotation_and_geometry_preserve_camera_frames(self):
        size = 2048, 2048
        for index in range(2):
            self.bmp(index, size)
        rows = self.catalog.images()
        source_digests = [digest(self.catalog.original(row)) for row in rows]
        camera = "동시 촬영"
        config = recipe(capture(camera, 1, "front", size, (0, 0, 1024, 2048), (300, 100, 450, 900)),
                        capture(camera, 2, "front", size, (1024, 0, 2048, 2048), (1400, 100, 1550, 900)))
        version = save_view_recipe(self.catalog, config)
        assign_capture(self.catalog, rows, version, camera)
        self.assertEqual(len(list(assignments(self.catalog))), 4)
        assign_capture(self.catalog, rows[:1], version, camera, {1: "시편-A", 2: "시편-B"})
        assign_capture(self.catalog, rows, version, camera)
        self.assertEqual({b["physical_id"] for b in assignments(self.catalog, {rows[0]["id"]})}, {"시편-A", "시편-B"})
        self.catalog.set_labels({rows[0]["id"]: "0 .2 .25 .03 .07\n0 .7 .25 .03 .07\n"})
        samples = assigned_samples(self.catalog, "appearance", image_ids={rows[0]["id"]})
        self.assertEqual([len(parse_yolo(row["label"], 1)) for row in samples], [1, 1])
        original = samples[0]["label"]
        test_box = (0, .5, .31, .1, .45)
        for region in (config["captures"][0]["product_roi"], config["captures"][0]["mark_roi"]):
            for actual, expected in zip(project_box(lift_box(test_box, region, size), size, region), test_box):
                self.assertAlmostEqual(actual, expected)
        session = prepare_roi_session(self.catalog, {rows[0]["id"]}, "marking")
        entry = read_json(session / "session.json")["images"][0]
        label = session / "작업 이미지" / Path(entry["file"]).with_suffix(".json")
        write_json(label, {"imagePath": entry["file"], "imageWidth": 150, "imageHeight": 800, "shapes":
                   [{"label": "laser_mark", "shape_type": "rectangle", "points": [[30, 100], [52, 600]]}]})
        self.assertEqual(sync_session(self.catalog, session)["updated"], 1)
        crop_rows = assigned_samples(self.catalog, "marking", image_ids={rows[0]["id"]})
        self.assertEqual([row["mark_status"] for row in crop_rows], ["present", "unknown"])
        original_json = label.read_bytes()
        label.write_bytes(b"{")
        self.assertIn("JSON 파일 읽기 실패", sync_session(self.catalog, session)["errors"][0])
        self.assertIn("JSON 파일 읽기 실패", assigned_samples(self.catalog, "marking", image_ids={rows[0]["id"]})[0]["mark_error"])
        label.write_bytes(original_json)
        self.assertEqual(sync_session(self.catalog, session)["errors"], [])
        self.assertIsNone(self.catalog.images()[0]["mark_label"])
        self.assertEqual(assigned_samples(self.catalog, "appearance", image_ids={rows[0]["id"]})[0]["label"], original)
        self.assertEqual(source_digests, [digest(self.catalog.original(row)) for row in rows])
        camera_path = self.catalog.original(rows[0])
        frame = image_load(camera_path)
        self.assertTrue(np.array_equal(frame[:, :1024], appearance_frame(
            {**crop_rows[0], "camera_path": str(camera_path)}, frame[100:900, 300:450])))
        with self.assertRaises(StudioError):
            validate_roi([0, 0, 2049, 2048], size)
        with self.assertRaises(StudioError):
            crop_image(np.zeros((100, 100, 3), np.uint8), [0, 0, 150, 150], size)
        self.catalog.set_labels({rows[0]["id"]: "0 .5 .25 .1 .05\n"})
        self.assertTrue(all(row["label_error"] for row in assigned_samples(self.catalog, "appearance",
                                                                           image_ids={rows[0]["id"]})))

    def test_roi_snapshots_split_sibling_crops_together_and_hold_recipe(self):
        size = (128, 128)
        config = recipe(capture("동시", 1, "front", size, (0, 0, 64, 128), (5, 5, 55, 118)),
                        capture("동시", 2, "front", size, (64, 0, 128, 128), (70, 5, 120, 118)))
        version = save_view_recipe(self.catalog, config)
        for index in range(32):
            self.bmp(index, size, "good" if index % 2 == 0 else "bad",
                     mark_status="present" if index % 2 else "absent")
        records = self.catalog.images()
        assign_capture(self.catalog, records, version, "동시")
        by_image = {row["id"]: row for row in records}
        for row in records:
            self.catalog.set_labels({row["id"]: "" if row["category"] == "good" else
                                     "0 .25 .50 .18 .22\n0 .75 .50 .18 .22\n"})
        for binding in assignments(self.catalog):
            category = by_image[binding["image"]]["category"]
            save_roi_label(self.catalog, binding["id"], "quality", category)
            marking = "" if category == "good" else "0 .24 .5 .05 .5\n" if binding["slot"] == 1 else "0 .74 .5 .05 .5\n"
            save_roi_label(self.catalog, binding["id"], "marking", marking)
        directory = build_dataset(self.catalog, (60, 20, 20), comparison=True, use_rois=True)
        independent = build_mark_dataset(self.catalog, "QS1", MarkPolicy(), (60, 20, 20), use_rois=True)
        for folder, dataset in ((directory, verify_dataset(directory)), (independent, verify_mark_dataset(independent))):
            self.assertTrue(dataset["view_rois"])
            bindings = {}
            for sample in dataset["samples"]:
                raw = sample["source_sha"]
                self.assertEqual(bindings.setdefault(raw, sample["split"]), sample["split"])
                self.assertIn("원본:" + raw, sample_keys(sample))
                self.assertEqual(sample["view_binding"]["recipe"], version)
                self.assertTrue((folder / sample["image"]).is_file())
            config["views"][1]["name"] = "저장한 사용자 방향"
            new = save_view_recipe(self.catalog, config)
            self.assertNotEqual(new, version)
            self.assertEqual(get_view_recipe(self.catalog, version)["views"][1]["name"], "좌측면")

    def test_aggregation_and_portable_dual_slot_onnx(self):
        size = (128, 128)
        full = (0, 0, 128, 128)
        config = recipe(capture("앞 1", 1, "front", size, full, full),
                        capture("앞 2", 2, "front", size, full, full),
                        capture("옆 1", 1, "side", size, full))
        self.assertEqual(len(validate_view_recipe(config)), 3)
        with self.assertRaisesRegex(StudioError, "필수 레이저"):
            validate_view_recipe(recipe(capture("옆", 1, "side", size, full)))
        app = fixtures.MarkingTests.register(self, "외관")
        mark = fixtures.MarkingTests.register(self, "마킹", marking=True)
        approve(self.catalog, app)
        approve(self.catalog, mark)
        for entry in config["captures"]:
            entry.update(appearance_model=app, marking_model=mark)
        version = save_view_recipe(self.catalog, config)
        exported = export_view_recipe(self.catalog, version, self.root)
        self.assertEqual(len(list(exported.glob("*.onnx"))), 2)
        engine = ViewInspector(exported)
        normal = np.full((128, 128, 3), 255, np.uint8)
        blank = np.zeros_like(normal)
        identities = {1: "실물-1", 2: "실물-2"}
        self.assertEqual(engine.view("옆 1", blank, identities)[0]["marking"]["status"], "NOT_APPLICABLE")
        for first, second, expected in ((normal, blank, ("OK", "NG")), (blank, normal, ("NG", "OK")),
                                        (normal, normal, ("OK", "OK")), (blank, blank, ("NG", "NG"))):
            results = engine.inspect({"앞 1": first, "앞 2": second, "옆 1": normal}, identities)
            self.assertEqual(tuple(results[slot]["status"] for slot in (1, 2)), expected)
            self.assertEqual([results[slot]["product_id"] for slot in (1, 2)], list(identities.values()))
        self.assertEqual(engine.inspect({"앞 2": normal, "옆 1": normal}, identities)[1]["status"], "INCOMPLETE")
        self.assertEqual(engine.inspect({"앞 1": normal, "앞 2": normal}, identities)[1]["status"], "INCOMPLETE")
        self.assertEqual(engine.inspect({"앞 1": blank[:10], "앞 2": normal, "옆 1": normal}, identities)[1]["status"], "ERROR")
        view = engine.view("앞 1", normal, identities)[0]
        view["marking"]["status"] = "REVIEW"
        self.assertEqual(aggregate(config, [view], identities)[1]["status"], "REVIEW")
        next(exported.glob("*.onnx")).write_bytes(b"changed")
        with self.assertRaises(StudioError):
            ViewInspector(exported)


if __name__ == "__main__":
    unittest.main()
