"""Local, synthetic input for demos and smoke runs. Never mix with a real study."""

import argparse
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from .manifest import record, write_line
from .paths import SPLITS

PLATE_BOX = (100, 122, 539, 261)


def example(label="粤B88888", *, crop=False):
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path("/System/Library/Fonts")
    chinese = ImageFont.truetype(os.getenv("PLATE_CJK_FONT", str(fonts / "STHeiti Medium.ttc")), 112)
    latin = ImageFont.truetype(
        os.getenv("PLATE_LATIN_FONT", str(fonts / "Supplemental/Arial Narrow Bold.ttf")), 112
    )
    image = Image.new("RGB", (640, 384), (85, 86, 86))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(PLATE_BOX, 9, fill=(0, 53, 174), outline="white", width=5)
    for i, c in enumerate(label):
        mask = Image.new("L", (150, 150))
        ImageDraw.Draw(mask).text((75, 75), c, font=latin if i else chinese, anchor="mm", fill=255)
        mask = mask.crop(mask.getbbox())
        # Keep narrow glyphs such as 1 narrow when centering them in their slot.
        width = min(45, round(90 * mask.width / mask.height))
        mask = mask.resize((width, 90))
        x = 116 + i * 58 + (16 if i >= 2 else 0) + (45 - width) // 2
        image.paste("white", (x, 147, x + width, 237), mask)
    draw.ellipse((220, 185, 232, 197), fill="white")
    if crop:
        left, top, right, bottom = PLATE_BOX
        image = image.crop((left, top, right + 1, bottom + 1))
    return np.asarray(image)[:, :, ::-1].copy()


def create(root):
    root.mkdir(parents=True, exist_ok=False)
    left, top, right, bottom = PLATE_BOX
    corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
    for group, split in enumerate(SPLITS):
        folder = root / split
        folder.mkdir()
        with (folder / "labels.jsonl").open("w", encoding="utf-8") as out:
            for i in range(4):
                label = "粤B" + str(10000 + 10 * group + i)
                ok, data = cv2.imencode(".png", example(label))
                if not ok:
                    raise OSError("Cannot write fixture")
                plate = dict(number=label, color="蓝", double_row=False, corners=corners)
                raw = data.tobytes()
                name = f"{i}.png"
                (folder / name).write_bytes(raw)
                row = record(
                    name, hashlib.sha256(raw).hexdigest(), 640, 384, [plate], split=split, source="synthetic"
                )
                write_line(out, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for 12 synthetic images")
    create(parser.parse_args().output)
