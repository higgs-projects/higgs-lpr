import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ocr.quality import blind, blind_report
from training import file_sha256


class BlindTest(unittest.TestCase):
    def test_grade_and_length(self):
        self.assertTrue(blind_report.unreadable("???"))
        self.assertFalse(blind_report.unreadable("?A?????"))
        self.assertEqual(blind.parse("A京A12345 B?B34567 C? D?123", 4)[1], ("B", "?B34567"))
        for data in ("A京A12?45", "B????", "X京A12345", "A京A12345 C?"):
            with self.assertRaises(ValueError):
                blind.parse(data, 1)

    def test_blind_lock_and_repeat_denominators(self):
        with (
            TemporaryDirectory() as tmp,
            closing(sqlite3.connect(":memory:")) as db,
            patch.object(blind, "OUT", Path(tmp)),
        ):
            db.executescript(blind.SCHEMA)
            db.execute("CREATE TABLE history(source,line,plate,outputs)")
            db.execute("INSERT INTO views VALUES(1,'x','one','image','hash','[]',1)")
            db.execute(
                "INSERT INTO predictions VALUES(1,?)",
                (json.dumps({a: "京A12345" for a in blind_report.LIVE}),),
            )
            for line in (1, 2):
                db.execute("INSERT INTO samples VALUES('one',?,0,'test',1,'京A12345')", (line,))
                db.execute(
                    "INSERT INTO history VALUES('one',?,0,?)",
                    (
                        line,
                        json.dumps({a: "京A12345" for a in blind_report.NAMES if a not in blind_report.LIVE}),
                    ),
                )
            db.commit()
            path = Path(tmp) / "page-00001.png"
            path.write_bytes(b"sample sheet")
            with self.assertRaises(ValueError):
                blind.submit(db, 1, "bad", "C?")
            self.assertEqual(blind.pending(db), 1)
            blind.submit(db, 1, file_sha256(path), "C?")
            with self.assertRaises(ValueError):
                blind.submit(db, 1, file_sha256(path), "A京A12345")
            self.assertIsNone(blind.pending(db))
            counts = blind_report.measures(db)
            self.assertEqual(counts["official", "all", "C"]["original"], 2)
            self.assertEqual(counts["unique", "all", "C"]["original"], 1)
            self.assertEqual(counts["unique", "all", "C"]["read_exact"], 0)
            self.assertEqual(counts["unique", "all", "C"]["blank_any"], 1)
            self.assertEqual(counts["official", "all", "C"]["blank_original"], 2)
