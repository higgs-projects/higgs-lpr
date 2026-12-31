"""Checks for local images, shared annotations and separate evaluation axes."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from training.data import cblprd
from training.data.custom_history import scan
from training.data.library import ARCHIVES, official_index, periods
from training.data.library.catalog import crop_manifests
from training.data.library.storage import ArchiveImage, crop_input
from training.data.manifest import manifest_rows, plate_ref, subset_key
from training.data.paths import settings
from training.evaluate import grouped_scores
from training.sampling.sampler import reserve_benchmarks


class NormalizedLibraryTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.originals = self.root / "originals"
        self.originals.mkdir()

    def test_local_first_missing_only(self):
        raw = b"scene"
        image = ArchiveImage(self.originals, "crpd", "scene.jpg", hashlib.sha256(raw).hexdigest())
        path = image.local_path()
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        self.assertEqual(image.read_bytes(), raw)
        with ZipFile(self.originals / ARCHIVES["crpd"], "w") as z:
            z.writestr(image.name, raw)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            image.read_bytes()
        path.unlink()
        self.assertEqual(image.read_bytes(), raw)

    def test_missing_synthetic_crop(self):
        digest = hashlib.sha256(b"crop").hexdigest()
        root = self.root / "datasets/cblprd"
        root.mkdir(parents=True)
        path = root / "train/images" / digest[:2] / (digest + ".jpg")
        row = dict(sha256=digest, origin_split="train", member="nested/id.jpg")
        (root / "index.jsonl").write_text(json.dumps(row))
        with ZipFile(self.originals / ARCHIVES["cblprd"], "w") as z:
            z.writestr(row["member"], b"crop")
        self.assertEqual(crop_input(root, path, "train", digest).read_bytes(), b"crop")

    def test_synthetic_lists_need_no_extracted_images(self):
        folder = self.root / "datasets/cblprd"
        folder.mkdir(parents=True)
        self.assertEqual(settings(root=self.root).tasks["cblprd"], folder)
        index = folder / "index.jsonl"
        with ZipFile(self.originals / ARCHIVES["cblprd"], "w") as z, index.open("w") as stream:
            for split, number in (("train", "桂A12345"), ("val", "皖B12345")):
                name = f"nested/{split}.jpg"
                z.writestr(name, split.encode())
                z.writestr(f"{split}.txt", f"{name} {number} 普通蓝牌\n")
                row = dict(
                    member=name,
                    origin_split=split,
                    width=160,
                    height=64,
                    sha256=hashlib.sha256(split.encode()).hexdigest(),
                    subset="普通蓝牌",
                    plates=[cblprd.annotation(number, "普通蓝牌")],
                )
                stream.write(json.dumps(row) + "\n")
        crop_manifests(self.root, index)
        for split in ("train", "val"):
            dest = folder / split
            self.assertFalse((dest / "images").exists())
            row = json.loads((dest / "labels.jsonl").read_bytes())
            ref = crop_input(folder, dest / row["image"], split, row["sha256"])
            self.assertEqual(ref.read_bytes(), split.encode())

        manifest = self.root / "pool.jsonl"
        cblprd.prepare(folder, None, manifest, None, 3912, reserved=(set(), set()))
        sample, = cblprd.samples(folder, manifest)
        self.assertEqual((sample.number, sample.path.read_bytes()), ("桂A12345", b"train"))
        local = sample.path.local_path()
        train = json.loads((folder / "train/labels.jsonl").read_bytes())
        self.assertEqual(local, folder / "train" / train["image"])
        local.parent.mkdir(parents=True)
        local.write_bytes(b"wrong image")
        with self.assertRaisesRegex(ValueError, "changed"):
            list(cblprd.samples(folder, manifest))

    def test_holdouts_include_unpublished_scenes_and_both_label_versions(self):
        def save(name, data):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            return hashlib.sha256(path.read_bytes()).hexdigest()

        protocols = {}
        for key in ARCHIVES:
            row = dict(origin_split="train", subset="base", sha256="a" * 64, plates=[])
            if key == "crpd":
                row.update(origin_split="test", subset="multi", plates=[dict(number="川A11111")])
                original = save("datasets/crpd/official.jsonl", row)
                corrected = dict(row, plates=[dict(number="皖A11111"), dict(number="桂B22222")])
                digest = save("datasets/crpd/index.jsonl", corrected)
                save("datasets/crpd/dataset.json", dict(index_sha256=digest))
            else:
                original = save(f"datasets/{key}/index.jsonl", row)
            protocol = dict(index_sha256=original)
            save(f"benchmarks/{key}.json", protocol)
            protocols[key] = protocol
        save("metadata/release.json", dict(benchmarks=protocols))
        for split, char, crop, number in (("val", "b", "d", "粤C33333"), ("test", "c", "e", "苏D44444")):
            scene = dict(
                kind="scene", source="crpd", split=split, sha256=char * 64, plates=[dict(number=number)]
            )
            save(f"manifests/detection/{split}/labels.jsonl", scene)
            save(f"manifests/recognition/{split}/labels.jsonl", plate_ref(scene, 0, crop * 64))
        blocked, seen = set(), set()
        reserve_benchmarks({self.root}, (blocked, seen))
        self.assertEqual(blocked, {"川A11111", "皖A11111", "桂B22222", "粤C33333", "苏D44444"})
        self.assertEqual(seen, {ch * 64 for ch in "abcde"})

    def test_split_and_plate_order(self):
        scene = dict(
            kind="scene",
            split="test",
            source="crpd",
            subset="double",
            sha256="a" * 64,
            plates=[dict(number="粤A12345"), dict(number="桂B23456")],
            time_of_day="night",
        )
        folder = self.root / "manifests/recognition/test"
        parent = self.root / "manifests/detection/test"
        for d in (parent, folder):
            d.mkdir(parents=True)
        (parent / "labels.jsonl").write_text(json.dumps(scene))
        refs = [json.dumps(plate_ref(scene, i, str(i) * 64)) for i in range(2)]
        manifest = folder / "labels.jsonl"
        manifest.write_text("\n".join(refs))
        rows = list(manifest_rows(folder, "test"))
        self.assertEqual([r["plates"][0]["number"] for r in rows], ["粤A12345", "桂B23456"])
        self.assertEqual(subset_key(rows[1]), "crpd/double")
        self.assertEqual(rows[1]["time_of_day"], "night")
        result = scan({"a" * 64: []}, [manifest], "tuning")
        self.assertEqual(result["images"], ["a" * 64])
        self.assertEqual(result["evidence"][0]["rows"], 2)
        self.assertIn("scene_sha256", result["evidence"][0])
        for bad in (refs[::-1], refs[:1], refs + refs):
            manifest.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                list(manifest_rows(folder, "test"))

    def test_official_and_time_labels(self):
        folder = self.root / "datasets/crpd"
        folder.mkdir(parents=True)
        (folder / "index.jsonl").write_text("edited")
        (folder / "official.jsonl").write_text("original")
        self.assertEqual(official_index(self.root, "crpd").read_text(), "original")
        row = json.dumps(dict(sha256="a" * 64, time_of_day="day")) + "\n"
        target = folder / "time_of_day.jsonl"
        target.write_text(row)
        self.assertEqual(periods(folder), {"a" * 64: "day"})
        target.write_text(row * 2)
        with self.assertRaises(ValueError):
            periods(folder)

    def test_weighted_groups(self):
        total, groups, times = grouped_scores(
            {
                ("ccpd2019/blur", "night"): Counter(rectified=3, recognition_exact=1),
                ("ccpd2019/fn", "unknown"): Counter(rectified=1, recognition_exact=1),
            },
            False,
            True,
        )
        self.assertEqual(total["rectified"], 4)
        self.assertEqual(groups["ccpd2019/blur"]["metrics"]["recognition_accuracy"], 1 / 3)
        self.assertEqual(times["unknown"]["counts"]["rectified"], 1)
        self.assertIsNone(times["day"]["metrics"]["recognition_accuracy"])
