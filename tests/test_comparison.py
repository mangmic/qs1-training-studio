import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qs1_studio.comparison_data import (assert_unexposed, check_derived, derived_dataset, detection_schedule,
                                        master_rows, prepare_experiment, record_path, training_stages)
from qs1_studio.comparison_eval import run_benchmark, variants
from qs1_studio.comparison_metrics import Thresholds, decision, summarize
from qs1_studio.core import StudioError, digest, image_load, read_json, write_json
from qs1_studio.datasets import groups
from qs1_studio.store import Catalog
from tests.smoke_comparison import fixtures


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        storage = tempfile.TemporaryDirectory(prefix="QS1-비교-")
        cls.addClassCleanup(storage.cleanup)
        cls.root = Path(storage.name)
        cls.catalog = Catalog(cls.root / "자료")
        cls.master = fixtures(cls.catalog, cls.root / "이미지", 80)
        cls.sha = digest(cls.master / "manifest.json")
        cls.manifest = master_rows(cls.master, cls.sha)
        cls.options = {"master": str(cls.master), "arch": "yolo26n", "device": "cpu", "epochs": 3, "batch": 4,
                       "imgsz": 160, "lr": .001, "seed": 17, "ratio": 125, "roi": [.25, .25, .75, .75],
                       "cls_epochs": 2, "cls_batch": 4, "cls_imgsz": 128}

    def test_group_separation_uses_product_id_and_capture_group(self):
        rows = [
            {"phash": "0000000000000000", "product_id": "A", "capture_group": "1"},
            {"phash": "ffffffffffffffff", "product_id": "a", "capture_group": "2"},
            {"phash": "ff00ff00ff00ff00", "product_id": "B", "capture_group": "2"},
            {"phash": "ff00ff00ff00ff03", "product_id": "C", "capture_group": "3"},
        ]
        self.assertEqual(groups(rows), [rows])
        self.assertTrue(all(len({row["split"] for row in group}) == 1 for group in groups(self.manifest["samples"])))
        self.assertTrue(all(row["image_id"] and row["dataset_version"] == self.manifest["version"]
                            for row in self.manifest["samples"]))

    def test_explicit_background_and_quality_change(self):
        catalog = Catalog(self.root / "양품 확인")
        source = next((self.root / "이미지").glob("*.png"))
        catalog.import_image(source, "good")
        row = catalog.images()[0]
        self.assertIsNone(row["label"])
        catalog.verify_background([row["id"]])
        self.assertEqual(catalog.images()[0]["label"], "")
        catalog.update_images([row["id"]], "bad", "", "", "")
        with self.assertRaises(StudioError):
            catalog.verify_background([row["id"]])
        catalog.update_images([row["id"]], "good", "", "", "")
        self.assertIsNone(catalog.images()[0]["label"])

    def test_master_rejects_missing_background_as_normal(self):
        prior = read_json(self.master / "manifest.json")
        row = next(row for row in prior["samples"] if row["category"] == "good")
        row["annotation_status"] = "missing"
        with patch("qs1_studio.comparison_data.verify_dataset", return_value=prior):
            with self.assertRaisesRegex(StudioError, "상자 없음 확인"):
                master_rows(self.master, self.sha)

    def test_defect_only_and_mixed_have_fixed_budget_and_same_defects(self):
        baseline, count = detection_schedule(self.manifest, 0, 200, 79)
        self.assertEqual(set(row["category"] for row in baseline), {"bad"})
        original = {row["sha"] for row in baseline}
        previous = set()
        for ratio in (50, 100, 200):
            mixed, sizes = detection_schedule(self.manifest, ratio, 200, 79)
            again, _ = detection_schedule(self.manifest, ratio, 200, 79)
            normal = {row["sha"] for row in mixed if row["category"] == "good"}
            self.assertEqual(sizes["normal_images"], len(normal))
            self.assertEqual({row["sha"] for row in mixed if row["category"] == "bad"}, original)
            self.assertEqual(mixed, again)
            self.assertEqual(len(mixed), count["epoch_images"])
            self.assertTrue(previous < normal)
            previous = normal

    def test_derived_sets_use_common_validation_and_exclude_final_test(self):
        config = {**self.options, "ratios": [0, 50, 100, 200]}
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            scratch = Path(scratch)
            for name in ("A", "B-50", "C"):
                attempt = scratch / name
                attempt.mkdir()
                location, counts = derived_dataset(attempt, config, self.manifest, name)
                self.assertEqual(check_derived(attempt), (location, counts))
                self.assertFalse((attempt / "dataset" / "test").exists())
                self.assertFalse((attempt / "dataset" / "images" / "test").exists())
            expected = {row["sha"][:16] for row in self.manifest["samples"] if row["split"] == "val"}
            for name in ("A", "B-50"):
                got = {path.stem.split("-")[1] for path in (scratch / name / "dataset/images/val").glob("*.png")}
                self.assertEqual(got, expected)
            classification = scratch / "C/dataset"
            self.assertEqual({path.name for path in (classification / "train").iterdir()}, {"GOOD", "DEFECTIVE"})
            self.assertEqual({path.stem[:16] for path in (classification / "val").rglob("*.png")}, expected)
            self.assertEqual(image_load(next((classification / "train").rglob("*.png"))).shape[:2], (80, 80))

    def test_three_mode_training_configuration(self):
        ratios = [0, 50, 100, 125, 200]
        self.assertEqual(training_stages("A", 100, ratios), ["A"])
        self.assertEqual(training_stages("B", 0, ratios), ["A"])
        self.assertEqual(training_stages("B", 125, ratios), ["B-125"])
        self.assertEqual(training_stages("C", 125, ratios), ["C"])
        self.assertEqual(training_stages("all", 125, ratios), ["A", "B-50", "B-100", "B-125", "B-200", "C"])
        self.assertEqual(variants(["A", "B-125", "C"], 125)["C-or"]["detector"], "B-125")
        with self.assertRaises(StudioError):
            training_stages("C", 0, ratios)
        with self.assertRaises(StudioError):
            variants(["A", "C"], 125)

    def test_fusion_and_threshold_validation(self):
        t = Thresholds()
        self.assertEqual(decision(.3, t)["status"], "NG")
        self.assertEqual(decision(.1, t)["status"], "OK")
        self.assertEqual(decision(.1, t, checks=False)["status"], "ERROR")
        self.assertEqual(decision(.1, t, None, "or")["status"], "ERROR")
        self.assertEqual(decision(float("nan"), t)["status"], "ERROR")
        for policy in ("detection", "or", "review"):
            self.assertEqual(decision(.3, t, .92, policy)["status"], "NG")
            self.assertEqual(decision(.3, t, .1, policy)["status"], "NG")
            self.assertTrue(decision(.3, t, .1, policy)["disagreement"])
            self.assertEqual(decision(.1, t, .52, policy)["status"], "REVIEW")
        self.assertEqual(decision(.1, t, .9, "or")["status"], "NG")
        self.assertEqual(decision(.1, t, .9, "detection")["status"], "REVIEW")
        self.assertEqual(decision(.22, t, .1, "review")["status"], "REVIEW")
        self.assertEqual(decision(.22, t, .1, "detection")["status"], "OK")
        self.assertEqual(decision(.22, Thresholds(detection=.20), .1, "review")["status"], "NG")
        for params in ({"good_max": .6}, {"defective_min": .5}, {"review_margin": .5}, {"detection": float("nan")}):
            with self.assertRaises(StudioError):
                Thresholds(**params)

    def test_product_decisions_metrics_and_latency(self):
        def row(key, index, category, raw, status, ms):
            return {"product_id": key, "sha": str(index), "category": category, "raw": raw, "status": status,
                    "defect_types": ["이물"] if category == "bad" else [], "disagreement": False, "ms": ms}
        result = summarize([row("A", 1, "bad", "OK", "REVIEW", 3), row("a", 2, "good", "OK", "OK", 2),
                            row("B", 3, "good", "ERROR", "ERROR", None), row("C", 4, "good", "OK", "OK", 9),
                            row("", 5, "bad", "NG", "NG", 1)])
        self.assertEqual((result["image_count"], result["units"], result["identified_products"]), (5, 4, 3))
        self.assertEqual((result["identified_good"], result["identified_bad"]), (2, 1))
        self.assertEqual(result["raw"]["fn"], 1)
        self.assertEqual(result["raw"]["coverage"], .75)
        self.assertEqual(result["handled"]["tp"], 2)
        self.assertEqual(result["handled"]["fp"], 1)
        self.assertEqual(result["handled"]["review_rate"], .25)
        self.assertEqual(result["handled"]["error_rate"], .25)
        self.assertEqual(result["handled"]["defects"]["이물"]["recall"], 1)
        self.assertEqual(result["product_p95_ms"], 9)
        self.assertEqual(result["product_mean_ms"], 5)

    def test_holdout_lock_blocks_reuse_in_other_experiments(self):
        catalog = Catalog(self.root / "잠금")
        a, b = catalog.root / "a", catalog.root / "b"
        rows = self.manifest["samples"]
        assert_unexposed(catalog, a, rows)
        assert_unexposed(catalog, a, rows, seal=True)
        assert_unexposed(catalog, a, rows, seal=True)
        with self.assertRaises(StudioError):
            assert_unexposed(catalog, b, rows, seal=True)
        with self.assertRaises(StudioError):
            assert_unexposed(catalog, a, rows)
        candidate = {**next(row for row in rows if row["split"] == "test"),
                     "sha": "new source", "image_sha": "new encoding", "split": "train"}
        with self.assertRaises(StudioError):
            assert_unexposed(catalog, b, [candidate])

    def test_frozen_report_and_production_registry_isolation(self):
        catalog = Catalog(self.root / "운영 보존")
        experiment = prepare_experiment(catalog, self.options)
        active_file = catalog.root / "운영.pt"
        active_file.write_bytes(b"existing production model")
        active = catalog.register_model(active_file, "기존 운영", "yolo26n")
        with catalog.db() as db:
            db.execute("UPDATE models SET approved=1 WHERE id=?", (active,))
        catalog.set("production", active)
        before = catalog.model(active)
        config_sha = digest(experiment / "experiment.json")
        for stage in ("A", "B-125", "C"):
            path = record_path(experiment, stage)
            path.parent.mkdir()
            weights = path.parent / "best.pt"
            weights.write_text(stage, encoding="utf-8")
            write_json(path, {"stage": stage, "best": str(weights), "best_sha": digest(weights), "initial_sha": "initial",
                              "master_sha": self.sha, "experiment_sha": config_sha, "epoch": 3,
                              "loader_images": 50, "loader_batches": 13,
                              "parameters": {"imgsz": 160, "batch_used": 4, "device_used": "cpu"},
                              "task": "classify" if stage == "C" else "detect"})
        val = experiment / "evaluations" / "validation"
        testing = experiment / "evaluations" / "test"
        val.mkdir(parents=True)
        testing.mkdir()
        fake_torch = SimpleNamespace(__version__="test")
        val_plan = {"experiment": str(experiment), "split": "val", "device": "cpu", "hybrid_ratio": 125,
                    "primary": "C-or", "thresholds": {"detection": .25}}
        seen = []

        def score(job, exp, cfg, model, spec, rows, split, torch):
            seen.append((split, model["stage"], tuple(row["sha"] for row in rows)))
            is_classifier = model["task"] == "classify"
            return {row["sha"]: {"ms": 2., "error": None, "value": .9 if is_classifier else []} for row in rows}

        with patch("qs1_studio.comparison_eval.score_model", side_effect=score):
            result = run_benchmark(val, val_plan, fake_torch)
            self.assertTrue(read_json(result["report"])["sweep"])
            test_plan = {"experiment": str(experiment), "split": "test", "validation": result["report"]}
            test = run_benchmark(testing, test_plan, fake_torch)
            report = read_json(test["report"])
            self.assertFalse(report["sweep"])
            self.assertEqual(report["spec"]["thresholds"]["detection"], .25)
            self.assertEqual(len({ids for split, stage, ids in seen if split == "test"}), 1)
            self.assertEqual(sum(split == "test" and stage == "B-125" for split, stage, ids in seen), 1)
            self.assertEqual(run_benchmark(testing, test_plan, fake_torch), test)
            self.assertEqual(sum(split == "test" for split, stage, ids in seen), 3)
            with self.assertRaisesRegex(StudioError, "고정"):
                run_benchmark(val, {**val_plan, "thresholds": {"detection": .45}}, fake_torch)
            original = read_json(result["report"])
            write_json(result["report"], {**original, "created": "changed"})
            with self.assertRaisesRegex(StudioError, "고정"):
                run_benchmark(testing, test_plan, fake_torch)
        self.assertEqual(catalog.models(), [before])
        self.assertEqual(catalog.setting("production"), active)
        self.assertEqual(active_file.read_bytes(), b"existing production model")
