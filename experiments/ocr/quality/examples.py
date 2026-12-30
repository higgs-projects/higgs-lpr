"""Small diagnostic contact sheets of original crops. Never use OCR to set the quality grades."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from training.benchmark import load_image
from training.data.library import official_index
from training.inference import rectify

from . import MODELS, OUT, ROOT, SOURCES
from .grade import LEVELS, TAGS
from .summarize import rows

NAMES = {
    "cnn_ctc": "CTC D",
    "spatial_attention": "Spatial D",
    "svtr": "SVTR-T D",
    "cnn_ctc_ref": "原版 CTC",
    "clearlpr": "ClearLPR",
}
LABEL = dict(
    day="估计白天",
    night="估计夜晚",
    uncertain="时段不明",
    na="无场景",
    directional="方向性拖影",
    diffuse="整体软化",
    small="低分辨率",
    glare="高光饱和",
    noisy_dark="暗部高频干扰",
    blocks="块效应明显",
    low_contrast="低对比度",
    other="无上述特征",
    L0="清晰",
    L1="轻微退化",
    L2="中度退化",
    L3="严重退化",
    L4="细节极少",
)


def criteria(r):
    level = r["level"]
    if level not in LEVELS:
        return
    if r["period"] in ("day", "night"):
        yield level + "-" + r["period"]
    for tag in r["tags"].split("|"):
        if tag != "other":
            yield tag
    ok = [r[m] == r["truth"] for m in MODELS]
    if level in ("L0", "L1") and all(ok[:3]):
        yield "clear"
    if level in ("L2", "L3", "L4"):
        if not ok[0] and ok[1] and ok[2]:
            yield "ctc_miss"
        if ok[0] and not ok[1]:
            yield "ctc_win"
        if ok[1] and len(r["svtr"]) != len(r["truth"]) and len(r["cnn_ctc"]) != len(r["truth"]):
            yield "length"
        if not any(ok[:3]):
            yield "all_miss"


def select(folder):
    # Use different digest offsets to avoid reusing the same crop for overlapping tags.
    sample = {}
    offsets = {tag: i * 3 for i, tag in enumerate(TAGS)}
    for key in SOURCES:
        path = folder / f"{key}.graded.csv"
        if key == "cblprd" or not path.exists():
            continue
        for r in rows(path):
            for label in criteria(r):
                pos = offsets.get(label, 0)
                if label not in sample or r["sha256"][pos:] < sample[label]["sha256"][pos:]:
                    sample[label] = r
    return sample


def pictures(sample):
    groups = defaultdict(lambda: defaultdict(list))
    for name, r in sample.items():
        groups[r["source"]][int(r["line"])].append((name, r))
    result = {}
    for key, wanted in groups.items():
        with (official_index(ROOT, key)).open() as f:
            for i, raw in enumerate(f, 1):
                if i not in wanted:
                    continue
                row = json.loads(raw)
                scene = load_image(ROOT, key, row)
                for name, r in wanted[i]:
                    p = row["plates"][int(r["plate_index"])]
                    assert r["truth"] == p["number"] and r["sha256"] == row["sha256"]
                    bgr = rectify(scene, p["corners"], (168, 48))
                    result[name] = (
                        Image.fromarray(bgr[:, :, ::-1]),
                        Image.fromarray(
                            cv2.resize(scene, (192, 144), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                        ),
                    )
                if len(wanted) == 1:
                    break
                del wanted[i]
    return result


@lru_cache(None)
def font(size):
    for filename in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(filename).exists():
            return ImageFont.truetype(filename, size)
    return ImageFont.load_default(size=size)


def contact(sample, images, names, path, title):
    names = [n for n in names if n in sample]
    if not names:
        return
    w, h = 1090, 112
    canvas = Image.new("RGB", (w, 104 + h * len(names) + 42), "#f0f4f6")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, t, size=18, color="#152e41"):
        draw.text((x, y), t, font=font(size), fill=color)

    text(20, 12, title, 25)
    for x, t in zip(
        [20, 190, 476, 632, 786, 940],
        ["来源与分级", "标注四角裁图", "原始标注", "CNN+CTC D", "Spatial D", "SVTR-T D"],
    ):
        text(x, 64, t, 17, "#456274")
    for i, n in enumerate(names):
        r = sample[n]
        y = 104 + i * h
        draw.rectangle((8, y - 5, w - 8, y + h - 10), fill="white")
        text(20, y + 4, r["source"].upper() + " · " + r["level"], 16)
        text(20, y + 34, LABEL[r["period"]], 16)
        text(20, y + 64, LABEL.get(n, LABEL[r["level"]]), 16, "#456274")
        canvas.paste(images[n][0].resize((266, 76), Image.Resampling.NEAREST), (190, y + 10))
        text(476, y + 30, r["truth"], 20)
        for x, m in zip((632, 786, 940), MODELS):
            s = r[m]
            color = "#08765e" if s == r["truth"] else "#b23824"
            text(x, y + 30, s or "空读", 19, color)
            if len(s) != len(r["truth"]):
                text(x, y + 58, f"{len(s)} 位", 14, color)
    text(
        20,
        canvas.height - 36,
        "绿色与原始标注一致，红色表示不同。裁图只放大展示，昼夜和退化类型均为图像估计。",
        15,
    )
    canvas.save(path)


def gallery(folder=OUT):
    sample = select(folder)
    images = pictures(sample)
    for key, (crop, scene) in images.items():
        crop.save(folder / f"{key}.png")
        scene.save(folder / f"{key}-scene.jpg", quality=93)
    for period in ("day", "night"):
        contact(
            sample,
            images,
            [g + "-" + period for g in LEVELS],
            folder / f"{period}-levels.png",
            LABEL[period] + "  /  同一时段下的五档清晰度",
        )
    contact(sample, images, TAGS[:-1], folder / "types.png", "退化类型  /  每类一个真实样本")
    contact(
        sample,
        images,
        ["clear", "ctc_win", "ctc_miss", "length", "all_miss"],
        folder / "cases.png",
        "识别分歧  /  按预测结果选取的示例",
    )
    (folder / "examples.json").write_text(json.dumps(sample, ensure_ascii=False, indent=1))
    return sample
