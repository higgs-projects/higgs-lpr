"""Source-level isolation for the CLPR tarball and the independent synthetic GLPD archive."""

import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from training import file_sha256
from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data import clpr, glpd
from training.data.paths import settings
from training.recipes.sampling import prepare, preview
from training.recognition.samples import training_samples


class PublicSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True))
        cfg = settings()
        fixtures(cfg)
        self.originals = self.root / "originals"
        self.data = cfg.tasks["recognition"]
        self.custom = cfg.tasks["custom"]
        (self.custom / "train").mkdir(parents=True)
        self.cfg = cfg
        self.recipe = self.root / "study.toml"

    def clpr_archive(self):
        folder = self.cfg.tasks["clpr"]
        folder.mkdir()
        labels = self.originals / "clpr_labels"
        labels.mkdir()
        texts = {
            "train.txt": [
                "base/a.jpg 桂A11111",
                "base/b.jpg 京A11222",
                "modelscope/val/c.jpg 京A11220",
                "modelscope/train/d.jpg 宁A22222",
                "base/e.jpg 云A55555",
            ],
            "val.txt": ["base/f.jpg 宁A22222"],
            "double_train.txt": ["CBLPRD_double/x.jpg 京B11111 双层黄牌"],
            "double_val.txt": ["CBLPRD_double/y.jpg 苏A11111 双层黄牌"],
        }
        with tarfile.open(self.originals / clpr.ARCHIVE, "w:gz") as archive:
            for i, (name, lines) in enumerate(texts.items()):
                (labels / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
                for j, line in enumerate(lines):
                    pixels = np.full((36, 94, 3), i * 10 + j, np.uint8)
                    raw = cv2.imencode(".jpg", pixels)[1].tobytes()
                    item = tarfile.TarInfo("images/" + line.split()[0])
                    item.size = len(raw)
                    archive.addfile(item, io.BytesIO(raw))
        hashes = {name: file_sha256(labels / name) for name in texts}
        hashes[clpr.ARCHIVE] = file_sha256(self.originals / clpr.ARCHIVE)
        self.enterContext(patch.dict(clpr.DIGESTS, hashes, clear=True))
        clpr.build(self.originals, folder)

    def glpd_archive(self):
        folder = self.cfg.tasks["glpd"]
        folder.mkdir()
        # Minimal fixture with repeated IDs and one number shared with CLPR.
        with (
            ZipFile(self.originals / glpd.GLPD_ARCHIVE, "w") as archive,
            (folder / "index.jsonl").open("w") as out,
        ):
            for i, n in enumerate(["桂A11111", "京A11222", "粤B22222", "粤B22222", "京D33333"]):
                raw = cv2.imencode(".png", np.full((40, 94, 3), 20 + i, np.uint8))[1].tobytes()
                name = f"GLPD_1000_31/{i}.png"
                archive.writestr(name, raw)
                print(
                    json.dumps(
                        dict(
                            source="glpd",
                            member=name,
                            role="synthetic",
                            plates=[dict(number=n)],
                            sha256=hashlib.sha256(raw).hexdigest(),
                        )
                    ),
                    file=out,
                )
        (self.originals / glpd.LABELS).write_text("test")
        (folder / "dataset.json").write_text(
            json.dumps(
                dict(
                    source="glpd",
                    files=glpd.inputs(self.originals),
                    index_sha256=file_sha256(folder / "index.jsonl"),
                )
            )
        )

    def options(self, sources, quota=0):
        content = (
            '[dataset]\ntask="recognition"\nsources=' + json.dumps(sources) + "\n"
            '[sampling]\nstrategy="province_balanced"\nsamples_per_epoch=8\n'
            "max_extra_per_number=4\nmax_province_share=0.5\n"
        )
        if quota:
            content += f'[synthetic]\nsource="glpd"\nsamples_per_epoch={quota}\n'
        self.recipe.write_text(content)
        return ["--recipe", str(self.recipe)]

    def test_source_isolation_validation_and_synthetic_draws(self):
        self.clpr_archive()
        self.glpd_archive()
        cv2.imwrite(str(self.custom / "train/桂A11111.jpg"), np.full((40, 90, 3), 73, np.uint8))
        cv2.imwrite(str(self.custom / "train/青A12345.jpg"), np.full((40, 90, 3), 92, np.uint8))
        flags = self.options(["crpd", "clpr", "custom"], 2)
        info = preview(parse_args(["sample", *flags]))
        self.assertEqual(info["sources"], {"crpd": 1, "clpr": 2, "custom": 2})
        self.assertEqual(info["clpr"]["excluded_main_numbers"], 1)
        self.assertEqual(info["glpd"]["prefixes"], {"京": 1, "粤": 1})
        args = parse_args(["train", "--run", "unit", *flags])
        run = self.root / "plan"
        run.mkdir()
        self.assertEqual(prepare(args, self.data, run, [1]), info)
        (run / "run.json").write_text(json.dumps(dict(sampling=info)))
        args.data = self.data
        pool = list(training_samples(args, run))
        self.assertEqual([p.number for p in pool[:4]], ["京B11220", "京C11110", "桂A11111", "云A55555"])
        self.assertEqual(len({p.number for p in pool}), 7)
        for sample in pool:
            self.assertEqual(sample.read((128, 40)).shape, (40, 128, 3))
        (run / "glpd.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Synthetic manifest"):
            list(training_samples(args, run))

    def test_independent_clpr_and_custom_recipes(self):
        self.clpr_archive()
        cv2.imwrite(str(self.custom / "train/赣A12345.jpg"), np.full((40, 90, 3), 44, np.uint8))
        info = preview(parse_args(["sample", *self.options(["crpd", "custom"])]))
        self.assertNotIn("clpr", info)
        self.assertEqual(info["custom"]["images"], 1)
        self.assertEqual(info["sources"]["crpd"], 1)
        self.assertEqual(info["isolation"]["excluded_main_numbers"], 1)
        isolation = info["isolation"]
        info = preview(parse_args(["sample", *self.options(["crpd", "clpr"])]))
        self.assertNotIn("custom", info)
        self.assertEqual(info["clpr"]["origins"], {"base": 2})
        self.assertEqual(info["isolation"], isolation)
        self.assertEqual(clpr.check(self.cfg.tasks["clpr"], self.originals, full=True)["images"], 8)
        (self.originals / "clpr_labels/train.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "revision"):
            preview(parse_args(["sample", *self.options(["crpd", "clpr"])]))

    def test_glpd_cannot_be_a_real_source(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["sample", *self.options(["crpd", "glpd"])])

    def test_glpd_archive_labels_and_image_count(self):
        folder = self.cfg.tasks["glpd"]
        folder.mkdir()
        raw = cv2.imencode(".png", np.zeros((32, 96, 3), np.uint8))[1].tobytes()
        labels = self.originals / glpd.LABELS
        with ZipFile(self.originals / glpd.GLPD_ARCHIVE, "w") as archive, labels.open("w") as out:
            for i in range(1000):
                archive.writestr(f"GLPD_1000_31/{i}.png", raw)
                print(f"{i}.png 青A{i:05d}", file=out)
        with patch.object(glpd, "PROVINCES", "青"):
            report = glpd.build(self.originals, folder)
            self.assertEqual(report["prefixes"], {"青": 1000})
            self.assertEqual(glpd.check(folder, self.originals, full=True), report)
            labels.write_text("0.png 青A00000\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                glpd.check(folder, self.originals)

    def test_public_source_in_custom_fails(self):
        row = json.loads((self.data / "train/labels.jsonl").read_text().splitlines()[-1])
        row["source"] = "CLPR_base"
        (self.custom / "train/labels.jsonl").write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Public dataset"):
            preview(parse_args(["sample", *self.options(["crpd", "custom"])]))

    def single_province_options(self, sources):
        options = self.options(sources)
        self.recipe.write_text(
            self.recipe.read_text()
            .replace("max_province_share=0.5", "max_province_share=1")
            .replace("samples_per_epoch=8", "samples_per_epoch=3")
        )
        return options

    def test_clpr_holdout_blocks_matching_bytes_both_in_custom_and_main_only(self):
        self.clpr_archive()
        with tarfile.open(self.originals / clpr.ARCHIVE, "r:gz") as archive:
            raw = archive.extractfile("images/base/f.jpg").read()
        (self.custom / "train/闽A12345.jpg").write_bytes(raw)
        current = preview(parse_args(["sample", *self.single_province_options(["crpd", "custom"])]))
        self.assertEqual(current["custom"]["excluded"], {"reserved": 1})
        public = preview(parse_args(["sample", *self.single_province_options(["crpd"])]))
        self.assertEqual(public["isolation"], current["isolation"])
        self.assertEqual(public["sources"], {"crpd": 1})

    def test_parent_and_colour_holdout_protect_all_siblings(self):
        from training.data import color
        from training.data.manifest import number_id, record
        from training.recipes.sampling import real_pool

        path = self.data / "train/labels.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[1]["scene_sha256"] = rows[0]["scene_sha256"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        _, counts, _, selection, excluded = real_pool(self.data, None, color_ids={number_id("京A11220")})
        self.assertEqual((counts, selection, excluded), ({"custom": 1}, {2}, 2))
        protected = self.custom / "test"
        protected.mkdir()
        row = record("photo.jpg", "f" * 64, 100, 50, [dict(number="京C11110")], split="test", source="local")
        (protected / "labels.jsonl").write_text(json.dumps(row))
        args = parse_args(["train", "--run", "unit", *self.single_province_options(["crpd"]), "--color"])
        target = self.root / "run"
        target.mkdir()
        prepare(args, self.data, target, [1])
        self.assertEqual(args._color_excluded, {rows[2]["sha256"]})
        self.assertFalse(list(color.crops(args.color, "train", excluded=args._color_excluded)))
        self.assertTrue(list(color.crops(args.color, "val", excluded=args._color_excluded)))
