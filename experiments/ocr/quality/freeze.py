"""Publish completed blind observations as test-only, source-ordered quality metadata."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from training import file_sha256
from training.artifacts import read, write_json
from training.data.paths import settings
from training.data.quality import SCHEMA, SOURCES, check, unreadable

from .blind import OUT, parse


def export_source(db, source, folder, spec):
    if spec != json.loads(db.execute("SELECT spec FROM protocols WHERE source=?", (source,)).fetchone()[0]):
        raise ValueError(f"Changed blind protocol: {source}")
    rows = db.execute(
        """
        SELECT s.source,s.line,s.plate AS plate_index,s.subset,v.sha AS sha256,s.view_id,
               r.grade,r.reading AS blind_read,v.valid AS valid_corners,
               r.reviewed AS reviewed_utc,r.sheet AS sheet_sha256
        FROM samples s JOIN views v ON v.id=s.view_id AND v.source=s.source
        JOIN reads r USING(view_id) WHERE s.source=? ORDER BY s.line,s.plate
    """,
        (source,),
    )
    path = folder / f"{source}.jsonl"
    grades, views = Counter(), set()
    blank = 0
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            item = dict(row)
            parse(item["grade"] + item["blind_read"], 1)
            item["unreadable"] = unreadable(item["blind_read"])
            grades[item["grade"]] += 1
            views.add(item["view_id"])
            blank += item["unreadable"]
            out.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    if grades.total() != spec["plates"]:
        raise ValueError(f"Incomplete reads: {source}")
    return dict(
        index_sha256=spec["index_sha256"],
        split=spec["origin_split"],
        sha256=file_sha256(path),
        plates=grades.total(),
        views=len(views),
        grades=dict(grades),
        unreadable=blank,
    )


def freeze(root, run=OUT):
    dest = root / "quality"
    if dest.exists():
        raise FileExistsError(f"Quality release already exists: {dest}")
    with TemporaryDirectory(dir=root, prefix=".quality-") as tmp:
        folder = Path(tmp)
        with closing(
            sqlite3.connect((run / "review.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            sources = {
                s: export_source(db, s, folder, read(root / "benchmarks" / f"{s}.json")) for s in SOURCES
            }
            views = sum(i["views"] for i in sources.values())
            if any(
                db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] != views
                for table in ("reads", "views")
            ):
                raise ValueError("Incomplete or orphaned blind observations")
        write_json(folder / "version.json", dict(schema=SCHEMA, version=run.name, sources=sources))
        check(root, folder)
        folder.rename(dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--run", type=Path, default=OUT)
    args = parser.parse_args()
    freeze(args.root.expanduser(), args.run.expanduser())
