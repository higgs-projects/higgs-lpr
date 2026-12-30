"""Read the public plates without showing annotation, source or model outputs to the reader."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from itertools import zip_longest

import cv2
import numpy as np

from training import OUTPUT, file_sha256
from training.artifacts import read, verify
from training.benchmark import load_image
from training.data.library import official_index
from training.data.manifest import check_corners
from training.data.quality import SOURCES as SOURCES_REAL
from training.inference import rectify

from . import ROOT

OUT = OUTPUT / "blind-01"
PAGE = 60
SCHEMA = """
CREATE TABLE views (
 id INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, source TEXT NOT NULL,
 member TEXT NOT NULL, sha TEXT NOT NULL, corners TEXT NOT NULL, valid INTEGER NOT NULL
);
CREATE TABLE samples (
 source TEXT, line INTEGER, plate INTEGER, subset TEXT, view_id INTEGER REFERENCES views(id),
 truth TEXT NOT NULL, PRIMARY KEY(source,line,plate)
);
CREATE INDEX by_view ON samples(view_id);
CREATE TABLE protocols (source TEXT PRIMARY KEY, spec TEXT);
CREATE TABLE reads (
 view_id INTEGER PRIMARY KEY REFERENCES views(id), grade TEXT NOT NULL CHECK (grade IN ('A','B','C','D')),
 reading TEXT NOT NULL, sheet TEXT NOT NULL, reviewed TEXT NOT NULL
);
CREATE TABLE predictions (
 view_id INTEGER PRIMARY KEY REFERENCES views(id), result TEXT NOT NULL
);
CREATE TABLE versions (model TEXT PRIMARY KEY, sha TEXT NOT NULL);
"""


def connect():
    db = sqlite3.connect(f"file:{OUT}/review.sqlite?mode=rw", uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def index():
    """Round robin across independently shuffled sources until all sources run out."""
    release = read(ROOT / "metadata/release.json")
    dest = OUT / "review.sqlite"
    stage = OUT / "building.sqlite"
    if dest.exists():
        raise FileExistsError(dest)
    stage.touch(exist_ok=False, mode=0o600)
    with closing(sqlite3.connect(stage)) as db, db:
        db.executescript(SCHEMA)
        groups = []
        for key in SOURCES_REAL:
            spec = read(ROOT / "benchmarks" / f"{key}.json")
            if release["benchmarks"][key] != spec:
                raise ValueError(f"Unpinned protocol: {key}")
            path = official_index(ROOT, key)
            verify(path, spec["index_sha256"])
            db.execute("INSERT INTO protocols VALUES (?,?)", (key, json.dumps(spec)))
            items = {}
            images = plates = 0
            with path.open() as fh:
                for line, row in enumerate(map(json.loads, fh), 1):
                    if row["origin_split"] != spec["origin_split"]:
                        continue
                    images += 1
                    for j, plate in enumerate(row["plates"]):
                        plates += 1
                        q = plate.get("corners")
                        try:
                            check_corners(q, row["width"], row["height"])
                            valid = True
                        except (TypeError, ValueError):
                            valid = False
                        coords = json.dumps(q, separators=(",", ":"))
                        # A different crop on the same image is a new review. Never key by truth.
                        token = f"blind-01/{key}/{row['sha256']}/{coords}"
                        if not q:
                            token += f"/{j}"
                        digest = hashlib.sha256(token.encode()).hexdigest()
                        args = digest, key, row["member"], row["sha256"], coords, valid
                        _, refs = items.setdefault(digest, (args, []))
                        refs.append((key, line, j, row["subset"], plate.get("number") or ""))
            if (images, plates) != (spec["images"], spec["plates"]):
                raise ValueError(f"Changed denominator: {key}")
            groups.append([items[k] for k in sorted(items)])
            print(key, "records", plates, "views", len(items))
        seq = 0
        for bundle in zip_longest(*groups):
            for entry in bundle:
                if entry is None:
                    continue
                seq += 1
                args, refs = entry
                db.execute("INSERT INTO views VALUES (?,?,?,?,?,?,?)", (seq, *args))
                db.executemany(
                    "INSERT INTO samples VALUES (?,?,?,?,?,?)", [(*r[:4], seq, r[4]) for r in refs]
                )
        print("total", seq, "sheets", math.ceil(seq / PAGE))
    os.link(stage, dest)
    stage.unlink()


def load(row):
    item = dict(member=row["member"], source=row["source"], sha256=row["sha"])
    return load_image(ROOT, item["source"], item), json.loads(row["corners"])


def tile(row, large=False):
    """Context from the raw scene plus the unenhanced 160x64 rectification."""
    im, q = load(row)
    if im is None:
        raise ValueError(f"Cannot decode view {row['id']}")
    height, width = im.shape[:2]
    if q and np.shape(q) == (4, 2):
        x, y, w, h = cv2.boundingRect(np.float32(q))
        context = im[
            max(0, y - h // 3) : min(height, y + h + h // 3), max(0, x - w // 6) : min(width, x + w + w // 6)
        ]
        crop = rectify(im, q)
    else:
        context = im
        crop = None
    if not context.size:
        context = im
    if large:
        return context
    out = np.full((148, 190, 3), 238, np.uint8)
    scale = min(186 / context.shape[1], 77 / context.shape[0])
    patch = cv2.resize(
        context, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    a, b = (190 - patch.shape[1]) // 2, (80 - patch.shape[0]) // 2
    out[b : b + patch.shape[0], a : a + patch.shape[1]] = patch
    if crop is not None:
        out[81:145, 27:187] = crop
    cv2.putText(
        out,
        str(1 + (row["id"] - 1) % PAGE),
        (1, 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return out


def pending(db):
    row = db.execute(
        "SELECT min(id) FROM views LEFT JOIN reads ON id=view_id WHERE view_id IS NULL"
    ).fetchone()[0]
    return (row - 1) // PAGE + 1 if row else None


def sheet(db, page):
    items = db.execute(
        "SELECT * FROM views WHERE id BETWEEN ? AND ? ORDER BY id", ((page - 1) * PAGE + 1, page * PAGE)
    ).fetchall()
    if not items:
        raise ValueError("No such page")
    path = OUT / f"page-{page:05}.png"
    if not path.exists():
        grid = np.zeros((math.ceil(len(items) / 6) * 148, 6 * 190, 3), np.uint8)
        for i, row in enumerate(items):
            y, x = divmod(i, 6)
            grid[y * 148 : (y + 1) * 148, x * 190 : (x + 1) * 190] = tile(row)
        temp = path.with_suffix(f".{os.getpid()}.png")
        if not cv2.imwrite(str(temp), grid):
            raise IOError(path)
        temp.replace(path)
    return path, len(items)


def parse(text, size):
    answers = text.split()
    if len(answers) != size:
        raise ValueError(f"Expected {size} reads, got {len(answers)}")
    rows = []
    for slot, answer in enumerate(answers, 1):
        grade, word = answer[0], answer[1:]
        if (
            grade not in "ABCD"
            or not 1 <= len(word) <= 12
            or any(
                not ("\u3400" <= c <= "\u9fff" or c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789?") for c in word
            )
            or (grade == "A" and ("?" in word or len(word) < 5))
            or (grade == "B" and not word.strip("?"))
        ):
            raise ValueError(f"Check slot {slot}")
        rows.append((grade, word))
    return rows


def submit(db, page, digest, text):
    path, size = sheet(db, page)
    verify(path, digest)
    entries = parse(text, size)
    now = datetime.now(timezone.utc).isoformat()
    with (OUT / "report.lock").open("a") as lock, db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        db.execute("BEGIN IMMEDIATE")
        if page != pending(db):
            raise ValueError("Expected next unread sheet")
        db.executemany(
            "INSERT INTO reads VALUES(?,?,?,?,?)",
            [((page - 1) * PAGE + i, grade, word, digest, now) for i, (grade, word) in enumerate(entries, 1)],
        )
    print("saved", page, size, "next", pending(db))


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("index", "next", "zoom", "submit", "status", "report"))
    parser.add_argument("--page", type=int)
    parser.add_argument("--slot", type=int, nargs="+")
    parser.add_argument("--sha")
    parser.add_argument("--count", type=int, default=1)
    opts = parser.parse_args()
    if opts.task == "index":
        index()
        return
    with closing(connect()) as db:
        current = pending(db)
        if opts.task == "status":
            print(
                "read / total",
                db.execute("select count(*) from reads").fetchone()[0],
                db.execute("select count(*) from views").fetchone()[0],
                "next",
                current,
            )
            for row in db.execute(
                "select source,count(*),count(r.grade) from samples left join reads r using(view_id) group by source"
            ):
                print(*row)
        elif opts.task == "next":
            if not current:
                print("Complete")
                return
            end = math.ceil(db.execute("SELECT count(*) FROM views").fetchone()[0] / PAGE)
            for page in range(current, min(end + 1, current + opts.count)):
                path, n = sheet(db, page)
                print(page, n, file_sha256(path), path)
        elif opts.task == "zoom":
            for slot in opts.slot:
                if not 1 <= slot <= PAGE or not opts.page:
                    raise ValueError("Missing page or invalid slot")
                row = db.execute(
                    "SELECT * FROM views WHERE id=?", ((opts.page - 1) * PAGE + slot,)
                ).fetchone()
                path = OUT / f"zoom-{opts.page}-{slot}.png"
                if not cv2.imwrite(str(path), tile(row, True)):
                    raise IOError(path)
                print(path)
        elif opts.task == "submit":
            if not opts.sha or opts.page != current or current is None:
                parser.error("Need the current page and its digest")
            submit(db, opts.page, opts.sha, sys.stdin.read())
        elif opts.task == "report":
            from .blind_report import publish

            publish(db)


if __name__ == "__main__":
    main()
