"""Frozen-input races and collector/export compatibility with legacy benchmarks."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_integration as integration
from skill_rsi.benchmarks.files import copy_public
from skill_rsi.evidence.io import read_json, write_json
from skill_rsi.rollout.export import export_batch
from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite


class FrozenInputRegressionTests(unittest.TestCase):
    def test_source_mutation_between_validation_and_copy_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "public"
            public.mkdir()
            (public / "source.txt").write_text("original input")
            write_json(root / "tasks.json", [
                {"id": "task", "instruction": "Read the public source.", "public_dir": "public"}
            ])
            manifest = freeze_suite({"kind": "manifest", "manifest": "tasks.json"},
                                    root, root / "frozen")
            suite = load_frozen_suite(manifest)
            task = suite.tasks()[0]

            def change_then_copy(source, destination):
                # Schedule a real file mutation after the source digest check.
                (source / "source.txt").write_text("changed during copy")
                copy_public(source, destination)

            with patch("skill_rsi.rollout.suites.copy_public", side_effect=change_then_copy), \
                    self.assertRaisesRegex(ValueError, "Copied public input digest"):
                suite.prepare(task, root / "actor")
            self.assertEqual((root / "actor/source.txt").read_text(), "changed during copy")


class CollectorRegressionTests(unittest.TestCase):
    # Reuse the real HTTP engine/proxy/subprocess fixture without inheriting tests.
    setUp = integration.IntegrationTests.setUp
    harness = integration.IntegrationTests.harness
    run_batch = integration.IntegrationTests.run_batch

    def test_legacy_command_evaluator_receives_execution_environment(self):
        verifier = self.root / "environment_verifier.py"
        verifier.write_text(
            "import json,sys\n"
            "from pathlib import Path\n"
            "request=json.load(sys.stdin)\n"
            "environment=request['environment']\n"
            "assert environment['kind']=='local'\n"
            "assert environment['workspace']==request['workspace']\n"
            "assert Path(request['workspace'],'result.txt').is_file()\n"
            "print(json.dumps({'score':1,'details':{'environment':environment}}))\n"
        )
        self.config.pop("tasks")
        self.config.pop("verifier")
        self.config.update(
            harnesses=[self.harness("chat")],
            benchmark={"kind": "manifest", "manifest": "tasks.json",
                       "evaluator": {"kind": "command", "argv": [sys.executable, str(verifier)]}},
        )
        self.assertEqual(self.run_batch()["trainable_rollouts"], 2)
        for attempt in read_json(self.root / "batch/batch.json")["attempts"]:
            receipt = read_json(Path(attempt["path"]) / "receipt.json")
            self.assertEqual(receipt["execution"]["environment"], receipt["environment"])
            score = read_json(Path(attempt["path"]) / "score.json")
            self.assertEqual(score["reward"], 1)
            self.assertEqual(score["metrics"]["environment"], receipt["environment"])

    def test_export_rejects_missing_required_metadata_and_accepts_legacy_receipts(self):
        self.config["harnesses"] = [self.harness("chat")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 2)
        receipt_paths = [Path(attempt["path"]) / "receipt.json"
                         for attempt in read_json(self.root / "batch/batch.json")["attempts"]]
        originals = [read_json(path) for path in receipt_paths]
        required = ("task_id", "group_size", "policy_version", "model", "sampling",
                    "input_sha256", "harness", "replica_index")
        for field in required:
            with self.subTest(missing=field):
                for path, original in zip(receipt_paths, originals, strict=True):
                    receipt = deepcopy(original)
                    receipt.pop(field)
                    write_json(path, receipt)
                report = export_batch(self.root / "batch", self.root / f"missing-{field}")
                self.assertEqual((report["groups"], report["rollouts"]), (0, 0))
                self.assertGreater(report["rejections"], 0)

        optional = ("suite_sha256", "task_revision", "execution_spec")
        for path, original in zip(receipt_paths, originals, strict=True):
            receipt = deepcopy(original)
            for field in optional:
                receipt.pop(field)
            write_json(path, receipt)
        report = export_batch(self.root / "batch", self.root / "legacy")
        self.assertEqual((report["groups"], report["rollouts"]), (1, 2))
        rows = [json.loads(line) for line in (self.root / "legacy/rollouts.jsonl").read_text().splitlines()]
        self.assertTrue(all(not set(optional).intersection(row) for row in rows))
        self.assertEqual({row["input_sha256"] for row in rows}, {originals[0]["input_sha256"]})

        # A partial migration must still reject disagreement in optional provenance.
        write_json(receipt_paths[0], originals[0])
        report = export_batch(self.root / "batch", self.root / "mixed-provenance")
        self.assertEqual((report["groups"], report["rollouts"]), (0, 0))


    def test_export_checks_resolved_images_without_comparing_ephemeral_resources(self):
        self.config["harnesses"] = [self.harness("chat")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 2)
        paths = [Path(attempt["path"]) / "receipt.json"
                 for attempt in read_json(self.root / "batch/batch.json")["attempts"]]
        for index, path in enumerate(paths):
            receipt = read_json(path)
            receipt["harness"]["runtime"] = {"image": "mutable-tag:one"}
            receipt["environment"] = {
                "container_id": f"episode-{index}",
                "task_image": {"resolved_image_id": "sha256:task"},
                "harness_runtime": {"resolved_image_id": "sha256:tool", "volume_name": f"volume-{index}"},
            }
            receipt["execution_images"] = {"task_image": "sha256:task", "harness_runtime": "sha256:tool"}
            write_json(path, receipt)
        report = export_batch(self.root / "batch", self.root / "matching-images")
        self.assertEqual((report["groups"], report["rollouts"]), (1, 2))
        lines = (self.root / "matching-images/rollouts.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        self.assertEqual(rows[0]["execution_images"],
                         {"task_image": "sha256:task", "harness_runtime": "sha256:tool"})
        changed = read_json(paths[1])
        changed["environment"]["harness_runtime"]["resolved_image_id"] = "sha256:changed-tag"
        changed["execution_images"]["harness_runtime"] = "sha256:changed-tag"
        write_json(paths[1], changed)
        report = export_batch(self.root / "batch", self.root / "mixed-images")
        self.assertEqual((report["groups"], report["rollouts"]), (0, 0))
        changed.pop("execution_images")
        write_json(paths[1], changed)
        report = export_batch(self.root / "batch", self.root / "missing-images")
        self.assertEqual(report["rollouts"], 0)
