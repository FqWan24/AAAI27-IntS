"""Offline protocol and end-to-end tests using a tiny, randomly initialized CLIP."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import open_clip
import torch
from torchvision.io import write_png

import main
from ints2.data import ClassSubset, class_order, load_protocols, load_splits, metadata


class ProtocolTests(unittest.TestCase):
    def test_presets(self):
        protocols = load_protocols()
        self.assertEqual(len(protocols), 44)
        for name, protocol in protocols.items():
            with self.subTest(config=name):
                self.assertEqual(protocol.batch_size, 64)
                labels, templates = metadata(protocol.dataset)
                self.assertTrue(all(t.count("{}") == 1 for t in templates))
                order = class_order(len(labels), protocol.order_seed)
                self.assertEqual(sorted(order), list(range(len(labels))))
                ends = protocol.boundaries(len(labels))
                self.assertEqual(ends[-1], len(labels))
                if name.endswith("task"):
                    self.assertEqual(len(ends), int(name.split("_")[-1][:-4]))

    def test_label_remapping(self):
        class Example:
            targets = (2, 1, 0, 2, 1)

            def __getitem__(self, i):
                return i, self.targets[i]

        subset = ClassSubset(Example(), [1, 0, 2], 1, 3)
        self.assertEqual(list(subset), [(2, 1), (0, 2), (3, 2)])


class PipelineTests(unittest.TestCase):
    def test_incremental_training(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(1)
        model = open_clip.CLIP(
            embed_dim=512,
            vision_cfg={"layers": 1, "width": 64, "patch_size": 32, "image_size": 224},
            text_cfg={
                "context_length": 77,
                "vocab_size": 49408,
                "width": 32,
                "heads": 2,
                "layers": 1,
            },
        )
        before = model.visual.conv1.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "test"):
                for i in range(100):
                    folder = root / "aircraft" / split / f"{i:03d}"
                    folder.mkdir(parents=True)
                    write_png(
                        torch.randint(256, (3, 12, 12), dtype=torch.uint8),
                        str(folder / "sample.png"),
                    )

            args = [
                "--config",
                "aircraft_50_10",
                "--data-root",
                tmp,
                "--device",
                "cpu",
                "--output-dir",
                tmp,
                "--rff-dim",
                "16",
            ]
            mapping = io.StringIO()
            with redirect_stdout(mapping):
                main.main([*args, "--check-data"])
            self.assertIn("000 -> 707-320", mapping.getvalue())
            with (
                patch("open_clip.create_model", return_value=model),
                redirect_stdout(io.StringIO()),
            ):
                main.main(args)
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertFalse(torch.equal(before, model.visual.conv1.weight))
            report = json.loads(next(root.glob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(report["settings"]["epochs"], 5)
            self.assertEqual(report["settings"]["lr"], 1e-6)
            self.assertEqual(report["protocol"]["batch_size"], 64)
            self.assertEqual(report["settings"]["cca_batch_size"], 64)
            stages = report["stages"]
            self.assertEqual([m["seen_classes"] for m in stages], [50, 60, 70, 80, 90, 100])
            self.assertEqual(report["last"], stages[-1]["top1"])
            self.assertAlmostEqual(report["avg"], sum(m["top1"] for m in stages) / len(stages))
            self.assertTrue(all(0 <= m["top1"] <= 100 for m in stages))

            # Renaming one folder must fail even if both splits still have 100 classes.
            (root / "aircraft/test/000").rename(root / "aircraft/test/extra")
            with self.assertRaisesRegex(ValueError, "same classes"):
                load_splits(root, "aircraft", False)
