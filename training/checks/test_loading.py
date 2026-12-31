"""CPU-only checks for ordered crop caching and prefetch."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from training.data.manifest import PlateSample
from training.recognition import INPUTS
from training.recognition.augmentation import Augmenter
from training.recognition.loading import CropReader, training_readers
from training.recognition.train import batches
from training.sampling.samples import read_batch


class LoadingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.data = [
            PlateSample(
                cv2.imencode(".jpg", rng.integers(0, 256, (48, 168, 3), dtype=np.uint8))[1].tobytes(),
                None,
                f"皖A{i:05d}",
                i,
            )
            for i in range(4)
        ]

    def test_partial_hot_and_paired(self):
        order = [1, 0, 1, 2, 0, 3, 0]
        size = (168, 48)
        with ThreadPoolExecutor(1) as pool:
            for capacity in (0, 2, 4):
                reader = CropReader(self.data, size, capacity)
                for ids in (order, order, [[0, 1], [2, -1]]):
                    expected = read_batch(self.data, ids, size, pool)
                    actual = list(reader.batches(ids, 3, pool, prefetch=True))
                    np.testing.assert_array_equal(np.concatenate([b[0] for b in actual]), expected[0])
                    self.assertEqual(sum((b[1] for b in actual), []), expected[1])
                    np.testing.assert_array_equal(np.concatenate([b[2] for b in actual]), expected[2])
                    for images, _, _ in actual:
                        images.fill(0)
                self.assertEqual(reader.ready.sum(), capacity)
                self.assertEqual(list(reader.batches([], 2, pool, prefetch=True)), [])

    def test_augmentation_and_resume(self):
        recipe = {
            "photometric": {"probability": 0.7},
            "deformation": {"segments": 3, "horizontal": 0.1, "vertical": 0.1},
        }
        order = np.array([1, 2, 1, 3, 2, 3, 0])
        for name in ("cnn_ctc", "clearlpr"):
            spec = INPUTS[name]
            with ThreadPoolExecutor(2) as pool:
                reader = CropReader(self.data, spec.size, 4)
                args = (self.data, 3, "cpu", pool, spec)
                expected = list(batches(*args, indices=order, augment=Augmenter(recipe, 41, 2)))
                aug = Augmenter(recipe, 41, 2)
                stream = batches(*args, indices=order, reader=reader, prefetch=True, augment=aug)
                actual = [next(stream)]
                saved = aug.state()
                stream.close()
                actual.extend(
                    batches(
                        *args,
                        indices=order[3:],
                        reader=reader,
                        prefetch=True,
                        augment=Augmenter(recipe, 41, 2, saved),
                    )
                )
                for (x, n, c), (y, m, d) in zip(expected, actual, strict=True):
                    self.assertTrue(torch.equal(x, y))
                    self.assertEqual(n, m)
                    self.assertTrue(torch.equal(c, d))

    def test_auto_limits_and_explicit_disable(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("training.recognition.loading.available_mib", return_value=4101),
        ):
            # A 1 MiB cache holds three 320 x 320 BGR crops with their flags.
            reader, val, prefetch = training_readers("cuda:0", (320, 320), self.data, self.data)
            self.assertEqual((len(reader.ready), len(val.ready), prefetch), (3, 0, True))
            reader, val, prefetch = training_readers("mps", (320, 320), self.data, self.data)
            self.assertEqual((len(reader.ready), len(val.ready), prefetch), (0, 0, False))
            os.environ.update(HIGGS_CROP_CACHE_MIB="0", HIGGS_PREFETCH="0")
            reader, val, prefetch = training_readers("cuda", (168, 48), self.data, self.data)
            self.assertEqual((len(reader.ready), len(val.ready), prefetch), (0, 0, False))

    def test_paired_cache_hits_and_fresh_targets(self):
        size = (160, 64)
        order = [[0, 2], [2, 1], [1, -1], [3, 0], [0, 1]]
        with ThreadPoolExecutor(2) as pool:
            for capacity in (2, 4):
                reader = CropReader(self.data, size, capacity)
                expected = read_batch(self.data, order, size, pool)
                with patch.object(reader, "_decode", wraps=reader._decode) as decode:
                    for _ in range(2):
                        images, numbers, ids = reader.read(order, pool)
                        np.testing.assert_array_equal(images, expected[0])
                        self.assertEqual(numbers, expected[1])
                        np.testing.assert_array_equal(ids, expected[2])
                        images.fill(0)
                    self.assertEqual(decode.call_count, 4 + (4 - capacity))

    def test_decode_error_propagates(self):
        bad = self.data[0]._replace(path=b"broken")
        reader = CropReader([bad], (160, 64), 1)
        with ThreadPoolExecutor(1) as pool, self.assertRaisesRegex(ValueError, "Unreadable"):
            list(reader.batches([0], 1, pool, prefetch=True))
        self.assertFalse(reader.ready[0])

    def test_queue_warmup_and_invalidation(self):
        # macOS lacks posix_fallocate. Use tiny temporary files to test layout and identity there.
        size = (168, 48)
        reserve = getattr(os, "posix_fallocate", lambda fd, offset, length: os.ftruncate(fd, length))
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, HIGGS_QUEUE_CACHE=root, HIGGS_CROP_CACHE_MIB="1", HIGGS_CROP_WARMUP="1"),
            patch.object(os, "posix_fallocate", reserve, create=True),
            patch("training.recognition.loading.available_mib", return_value=16384),
            patch("training.recognition.loading.shutil.disk_usage") as usage,
        ):
            usage.return_value.free = 16 * 2**30
            reader, val, _ = training_readers("cuda", size, self.data, self.data[:1])
            self.assertEqual((reader.ready.sum(), val.ready.sum()), (4, 1))
            expected = reader.pixels.copy()
            del reader, val
            os.environ["HIGGS_CROP_WARMUP"] = "0"
            reader, _, _ = training_readers("cuda", size, self.data)
            self.assertEqual(reader.ready.sum(), 4)
            np.testing.assert_array_equal(reader.pixels, expected)
            del reader
            reader, _, _ = training_readers("cuda", size, self.data[::-1])
            self.assertFalse(reader.ready.any())
            del reader
            usage.return_value.free = 0
            reader, _, _ = training_readers("cuda", size, self.data)
            self.assertTrue(reader.pixels.flags.owndata)
            self.assertFalse(reader.ready.any())
