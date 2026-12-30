"""Guard split isolation across public sources and test-only personal data."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from training.checks.test_tasks import fixtures
from training.cli import parse_args
from training.data.paths import settings
from training.sampling.sampler import prepare


class PublicSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, {"PLATE_ROOT": str(self.root)}, clear=True))
        config = self.root / "library.toml"
        config.write_text(
            '[tasks]\ndetector="manifests/detection"\nrecognition="manifests/recognition"\n'
            'color="manifests/color"\ncustom="datasets/custom"\n'
        )
        os.environ["PLATE_CONFIG"] = str(config)
        cfg = settings()
        fixtures(cfg)
        self.originals = self.root / "originals"
        self.data = cfg.tasks["recognition"]
        self.custom = cfg.tasks["custom"]
        self.custom.mkdir(parents=True)
        self.cfg = cfg
        self.recipe = self.root / "study.toml"

    def options(self, sources):
        content = (
            '[dataset]\ntask="recognition"\nsources=' + json.dumps(sources) + "\n"
            '[sampling]\nstrategy="province_balanced"\nsamples_per_epoch=8\n'
            "max_extra_per_number=4\nmax_province_share=0.5\n"
        )
        self.recipe.write_text(content)
        return ["--recipe", str(self.recipe)]

    def test_only_real_sources_in_main_pool(self):
        for source in ("cblprd", "custom", "unsupported"):
            with self.subTest(source=source), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["sample", *self.options(["crpd", source])])

    def test_only_cblprd_can_supplement_recognition(self):
        flags = self.options(["crpd"])
        with self.recipe.open("a") as stream:
            stream.write('[synthetic]\nsource="unknown"\nsamples_per_epoch=2\n')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["sample", *flags])

    def single_province_options(self, sources):
        options = self.options(sources)
        self.recipe.write_text(
            self.recipe.read_text()
            .replace("max_province_share=0.5", "max_province_share=1")
            .replace("samples_per_epoch=8", "samples_per_epoch=3")
        )
        return options

    def test_parent_and_colour_holdout_protect_all_siblings(self):
        from training.data import color
        from training.data.manifest import number_id, record
        from training.sampling.sampler import real_pool

        path = self.data / "train/labels.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[1]["scene_sha256"] = rows[0]["scene_sha256"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        _, counts, _, selection, excluded = real_pool(self.data, None, color_ids={number_id("京A11220")})
        self.assertEqual((counts, selection, excluded), ({"fixture": 1}, {2}, 2))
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
