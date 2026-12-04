import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.core import StudioError, digest, image_load, read_json, write_json
from qs1_studio.datasets import appearance_inputs, build_dataset, import_labels, parse_yolo, verify_dataset
from qs1_studio.fixed_roi import (class_enabled, export_fixed, hook_class_id, import_fixed, match_regions,
                                  matching_images, new_recipe, recipe_samples, reference_path, register_reference)
from qs1_studio.marking import MarkPolicy
from qs1_studio.marking_data import build_mark_dataset, verify_mark_dataset
from qs1_studio.segmentation import parse_segments
from qs1_studio.store import Catalog
from qs1_studio.view_recipes import delete_unused_fixed, get_view_recipe, save_view_recipe, view_recipes


def picture(seed):
    frame = np.random.default_rng(seed).integers(0, 255, (140, 200, 3), dtype=np.uint8)
    return cv2.imencode(".bmp", frame)[1].tobytes()


def fixture_recipe(catalog):
    config = new_recipe("QS1")
    config["name"] = "로봇 촬영 검사"
    for index, view in enumerate(config["views"]):
        sha, size = register_reference(catalog, picture(index))
        view.update(reference=sha, size=size, capture=f"CAP-{index}")
        for slot, roi in [(1, [20, 20, 100, 120]), (2, [100, 20, 190, 120])]:
            regions = [{"id": f"a-{slot}", "name": "외관", "roi": roi, "task": "appearance"}]
            if index == 0 and slot == 1:
                regions.extend({"id": task, "name": task, "roi": roi, "task": task}
                               for task in ("marking", "presence", "custom"))
            config["captures"].append({"view": view["id"], "slot": slot, "regions": regions})
    return config


class FixedRoiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="QS1 고정 ROI ")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.catalog = Catalog(self.root / "자료")
        self.catalog.set_classes(["스크래치"])
        self.config = fixture_recipe(self.catalog)

    def capture(self, index, position, shapes, product="QS1"):
        path = self.root / f"한글 {index}.bmp"
        path.write_bytes(picture(100 + index))
        self.assertTrue(self.catalog.import_image(path, "bad", product, position=position))
        write_json(path.with_suffix(".json"), {"imagePath": path.name, "imageWidth": 200,
                                               "imageHeight": 140, "shapes": shapes})
        return path

    def test_four_views_slots_batch_and_portable_immutable_versions(self):
        self.config["approved"] = True
        version_one = save_view_recipe(self.catalog, self.config)
        for index in range(4):
            self.capture(index, f"CAP-{index}", [])
        self.capture(4, "정면 / 슬롯 2", [])
        self.capture(5, "위치 없음", [])
        self.capture(6, "정면", [], "다른 제품")
        entries = list(matching_images(self.catalog, get_view_recipe(self.catalog, version_one)))
        self.assertEqual(len(entries), 6)
        matched = {(row["position"], row["capture_id"], row["gripper_slot"]): (regions, reason)
                   for row, regions, reason in entries}
        for index in range(4):
            self.assertEqual({item["slot"] for item in matched["", f"CAP-{index}", None][0]}, {1, 2})
        self.assertEqual({item["slot"] for item in matched["정면", "", 2][0]}, {2})
        self.assertTrue(matched["", "위치 없음", None][1])
        with self.assertRaisesRegex(StudioError, "해상도"):
            match_regions(self.config, {"product": "QS1", "position": "정면", "width": 2048, "height": 2048})
        changed = get_view_recipe(self.catalog, version_one)
        changed["views"][0]["name"] = "앞쪽"
        changed["approved"] = False
        version_two = save_view_recipe(self.catalog, changed)
        self.assertEqual(get_view_recipe(self.catalog, version_two)["version"], 2)
        old = get_view_recipe(Catalog(self.catalog.root), version_one)
        self.assertEqual(old["views"][0]["name"], "정면")
        self.assertTrue(old["approved"])
        path = self.root / "레시피.json"
        export_fixed(self.catalog, version_one, path)
        self.assertIn("로봇 촬영 검사", path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(StudioError, "보존"):
            export_fixed(self.catalog, version_one, path)
        other = Catalog(self.root / "가져오기")
        restored = get_view_recipe(other, import_fixed(other, path))
        self.assertEqual(restored, old)
        for view in restored["views"]:
            self.assertEqual(digest(reference_path(other, view["reference"])), view["reference"])

    def test_detection_segmentation_clipping_and_original_integrity(self):
        shapes = [{"label": "스크래치", "shape_type": "rectangle", "points": [[10, 30], [45, 70]]},
                  {"label": "스크래치", "shape_type": "polygon", "points": [[40, 80], [60, 100], [40, 130]]}]
        paths = [self.capture(i, "CAP-0 / 슬롯 1", shapes) for i in range(6)]
        self.assertFalse(import_labels(self.catalog, self.root, "json")["errors"])
        signature = {path: digest(path) for frame in paths for path in (frame, frame.with_suffix(".json"))}
        rows_before = self.catalog.images()
        classes_before = self.catalog.class_records()
        version = save_view_recipe(self.catalog, self.config)
        rows, notices = recipe_samples(self.catalog, version)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(notices), 12)
        self.assertEqual({item["type"] for item in notices}, {"truncated"})
        for task in ("detect", "segment"):
            dataset = build_dataset(self.catalog, ratios=(50, 50, 0), recipe_id=version, task=task, coarse=True)
            verify_dataset(dataset)
            manifest = read_json(dataset / "manifest.json")
            sample = manifest["samples"][0]
            self.assertEqual(manifest["roi_recipe"]["id"], version)
            self.assertEqual(sample["view_binding"]["product_roi"], [20, 20, 100, 120])
            self.assertEqual(image_load(dataset / sample["image"]).shape[:2], (100, 80))
            text = (dataset / sample["label"]).read_text(encoding="utf-8")
            if task == "detect":
                self.assertEqual(parse_yolo(text, 1)[0], (0, .15625, .3, .3125, .4))
            else:
                segments = parse_segments(text, 1)
                self.assertAlmostEqual(max(y for _, y in segments[1][1]), 1)
                self.assertAlmostEqual(min(x for x, _ in segments[0][1]), 0)
        full = build_dataset(self.catalog, ratios=(50, 50, 0))
        manifest = read_json(full / "manifest.json")
        self.assertEqual(image_load(full / manifest["samples"][0]["image"]).shape[:2], (140, 200))
        fields = ("sha", "geometry", "mark_geometry", "label", "mark_label", "width", "height")
        self.assertEqual([[row[field] for field in fields] for row in self.catalog.images()],
                         [[row[field] for field in fields] for row in rows_before])
        self.assertTrue(all(digest(self.catalog.original(row)) == row["sha"] for row in rows_before))
        self.assertEqual(self.catalog.class_records(), classes_before)
        self.assertEqual({path: digest(path) for path in signature}, signature)

    def test_unexpected_loss_requires_explicit_allowance(self):
        shapes = [{"label": "스크래치", "shape_type": "rectangle", "points": [[1, 1], [12, 12]]}]
        self.capture(1, "정면", shapes)
        self.assertFalse(import_labels(self.catalog, self.root, "json")["errors"])
        version = save_view_recipe(self.catalog, self.config)
        with self.assertRaisesRegex(StudioError, "제외되는 라벨 1건"):
            build_dataset(self.catalog, recipe_id=version, allow_exclusions=True)

    def test_marking_dataset_uses_only_configured_marking_regions(self):
        for index in range(18):
            shapes = [{"label": "레이저 마킹", "shape_type": "rectangle",
                       "points": [[35, 35], [45, 75]]}] if index % 2 == 0 else []
            path = self.capture(index, "정면", shapes)
            row = next(row for row in self.catalog.images() if row["name"] == path.name)
            self.catalog.patch_images([row["id"]], {"capture_group": f"독립 촬영 {index // 2}"})
        self.assertFalse(import_labels(self.catalog, self.root, "json")["errors"])
        absent = [row["id"] for row in self.catalog.images() if row["mark_status"] != "present"]
        self.assertEqual(len(absent), 9)
        self.catalog.patch_images(absent, {"mark_status": "absent"})
        version = save_view_recipe(self.catalog, self.config)
        data = build_mark_dataset(self.catalog, "QS1", MarkPolicy(), (40, 30, 30), recipe_id=version)
        verify_mark_dataset(data)
        manifest = read_json(data / "manifest.json")
        self.assertEqual(manifest["roi_recipe"]["id"], version)
        self.assertEqual(len(manifest["samples"]), 18)
        self.assertTrue(all(row["view_binding"]["slot"] == 1 for row in manifest["samples"]))

    def test_multiple_positions_have_independent_references_and_explicit_slots(self):
        view = self.config["views"][3]
        sha, size = register_reference(self.catalog, picture(12))
        view["positions"] = [{"position_id": "alternate", "capture": "하면 단독", "reference": sha,
                              "size": size, "require_slot": True}]
        self.config["captures"].append({"view": "하면", "position": "alternate", "slot": 2,
                                        "regions": [{"id": "only", "name": "단독 촬영", "task": "custom",
                                                     "roi": [0, 0, 75, 90]}]})
        identifier = save_view_recipe(self.catalog, self.config)
        config = get_view_recipe(self.catalog, identifier)
        frame = {"product": "QS1", "width": 200, "height": 140}
        self.assertEqual([r["slot"] for r in match_regions(config, {**frame, "position": "CAP-3"})], [1, 2])
        self.assertEqual([r["slot"] for r in match_regions(config, {**frame, "position": "하면 단독 / 슬롯 2"})], [2])
        with self.assertRaisesRegex(StudioError, "레시피 슬롯"):
            match_regions(config, {**frame, "position": "하면 단독 / 슬롯 1"})
        for position, message in [("하면 단독", "슬롯 번호"), ("하면", "촬영 ID")]:
            with self.assertRaisesRegex(StudioError, message):
                match_regions(config, {**frame, "position": position})
        export = self.root / "복수위치.json"
        export_fixed(self.catalog, identifier, export)
        other = Catalog(self.root / "복원")
        restored = get_view_recipe(other, import_fixed(other, export))
        self.assertEqual(restored, config)
        self.assertEqual(digest(reference_path(other, sha)), sha)
        delete_unused_fixed(self.catalog, identifier)
        self.assertNotIn(identifier, {row["id"] for row in view_recipes(self.catalog)})
        self.assertTrue(reference_path(self.catalog, sha).exists())
        self.assertEqual(get_view_recipe(self.catalog, save_view_recipe(self.catalog, config))["version"], 2)

    def test_bottom_hook_dataset_preserves_boxes_and_excludes_conflicting_pixels(self):
        self.catalog.set_classes(["스크래치", "후크불량", "단자불량"])
        records = self.catalog.class_records()
        hook = hook_class_id(records)
        hook_record = next(record for record in records if record["id"] == hook)
        self.assertEqual([class_enabled(view, hook_record, hook) for view in self.config["views"]],
                         [False, False, False, True])
        self.config["views"][0]["class_enabled"] = {records[2]["id"]: False}
        entry = next(item for item in self.config["captures"] if (item["view"], item["slot"]) == ("하면", 1))
        entry["regions"].extend([
            {"id": "left", "name": "좌측 후크", "task": "hook_left", "roi": [20, 20, 72, 95]},
            {"id": "right", "name": "우측 후크", "task": "hook_right", "roi": [100, 20, 160, 95]}])

        def box(label, points):
            return {"label": label, "shape_type": "rectangle", "points": points}

        left = box("후크불량", [[30, 30], [60, 60]])
        right = box("후크불량", [[110, 30], [140, 60]])
        outside = box("스크래치", [[80, 30], [95, 60]])
        front = self.capture(20, "정면", [box("단자불량", [[32, 25], [52, 60]])])
        good = [self.capture(i, "하면 / 슬롯 1", [left, right, outside]) for i in range(6)]
        conflict = self.capture(21, "하면 / 슬롯 1", [left, right, box("스크래치", [[22, 24], [40, 45]])])
        truncated = self.capture(22, "하면 / 슬롯 1", [box("후크불량", [[10, 30], [60, 60]]), right])
        originals = {p: digest(p) for image in [front, conflict, truncated, *good]
                     for p in (image, image.with_suffix(".json"))}
        self.assertFalse(import_labels(self.catalog, self.root, "json")["errors"])
        recipe = save_view_recipe(self.catalog, self.config)
        front_rows, targets, issues, _, _ = appearance_inputs(self.catalog, recipe_id=recipe, view_id="정면", crop=False)
        self.assertEqual([record["name"] for record in targets], ["스크래치"])
        self.assertTrue(any(row["name"].startswith(front.name) and row["label_error"] for row in front_rows))
        self.assertTrue(any(item["type"] == "conflict" for item in issues))

        selection = ("하면", "CAP-3", 1, "left")
        dataset = build_dataset(self.catalog, (50, 50, 0), recipe_id=recipe, view_id="하면",
                                region_task="hook_left", selected_region=selection, allow_exclusions=True)
        manifest = verify_dataset(dataset)
        self.assertEqual(manifest["config"]["names"], ["후크불량"])
        self.assertEqual(manifest["class_map"][0]["id"], hook)
        self.assertEqual(manifest["class_map"][0]["yolo_id"], 0)
        self.assertEqual(len(manifest["samples"]), 6)
        for sample in manifest["samples"]:
            _, x, y, w, h = parse_yolo((dataset / sample["label"]).read_text(encoding="utf-8"), 1)[0]
            self.assertAlmostEqual((x - w/2)*52, 10)
            self.assertAlmostEqual((y - h/2)*75, 10)
            self.assertAlmostEqual(w*52, 30)
            self.assertAlmostEqual(h*75, 30)
        excluded = manifest["preparation"]["excluded"]
        self.assertTrue(any(row["name"].startswith(conflict.name) and "대상 외" in row["reason"] for row in excluded))
        self.assertTrue(any(row["name"].startswith(truncated.name) and "사각형 전체" in row["reason"] for row in excluded))
        self.assertNotIn(front.name, {row["name"] for row in excluded})
        both = build_dataset(self.catalog, (50, 50, 0), recipe_id=recipe, view_id="하면",
                             region_task="hooks", allow_exclusions=True)
        both_samples = verify_dataset(both)["samples"]
        self.assertEqual(len(both_samples), 14)
        self.assertEqual({row["view_binding"]["task"] for row in both_samples}, {"hook_left", "hook_right"})
        source_splits = {}
        for sample in both_samples:
            self.assertEqual(source_splits.setdefault(sample["source_sha"], sample["split"]), sample["split"])
        with self.assertRaisesRegex(StudioError, "사용한 레시피"):
            delete_unused_fixed(self.catalog, recipe)
        manifest_hash = digest(dataset / "manifest.json")
        self.config["name"] = "수정한 검사"
        save_view_recipe(self.catalog, self.config)
        self.assertEqual(manifest_hash, digest(dataset / "manifest.json"))
        self.assertEqual({p: digest(p) for p in originals}, originals)
        self.assertEqual(self.catalog.class_records(), records)
