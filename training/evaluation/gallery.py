"""Local HTML for inspection of unresolved CRPD annotations at their original pixel scale."""

import base64
import html
import json

import cv2
import numpy as np

from training import file_sha256
from training.artifacts import read
from training.benchmark import load_image
from training.data.library import official_index
from training.data.library.catalog import road_labels
from training.data.library.storage import archive

from . import excluded, review


def gallery(root, destination):
    spec = read(root / "benchmarks/crpd.json")
    index = official_index(root, "crpd")
    audit = review("crpd", spec)
    if not audit or file_sha256(index) != spec["index_sha256"]:
        raise ValueError("The CRPD review belongs to another release")
    original = archive(root / "originals", "crpd")
    cards = []
    with index.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["origin_split"] != spec["origin_split"]:
                continue
            for i, plate in enumerate(row["plates"]):
                if not excluded(row, i, audit):
                    continue
                member = row["member"]
                item = audit[member, i]
                label = member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if road_labels(original.read(label))[i] != plate:
                    raise ValueError(f"Original CRPD label differs from index: {label}")
                image = load_image(root, "crpd", row)
                x, y, w, h = cv2.boundingRect(np.int32(plate["corners"]))
                roi = image[max(y - h // 2, 0) : y + h + h // 2, max(x - w // 6, 0) : x + w + w // 6]
                png = base64.b64encode(cv2.imencode(".png", roi)[1]).decode()
                candidate = html.escape(item["candidate"] or "无")
                cards.append(f"""<article><small>{len(cards) + 1:02d}　{html.escape(member)} · 第 {i + 1} 块</small>
                <div><img src="data:image/png;base64,{png}" alt="标注框附近的原图像素"></div>
                <b>{html.escape(plate["number"])}</b>　候选字 {candidate}　<small>{w} × {h} px</small>
                <p>{html.escape(item["reason"])}</p></article>""")
    if len(cards) != len(audit):
        raise ValueError("Incomplete CRPD review")
    destination.write_text(
        """<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>CRPD 标注复核</title>
    <style>body{max-width:1120px;background:#f2f6fa;margin:30px auto;color:#163449;font:16px/1.6 system-ui;padding:10px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(325px,100%),1fr));gap:14px}
    article{background:white;border-radius:12px;padding:16px}small{color:#496b7f;font-size:12px}
    div{display:flex;align-items:center;height:168px;background:#152334;margin:10px 0}
    img{width:100%;max-height:100%;object-fit:contain}p{margin-bottom:0}b{font-size:20px}</style>
    <h1>CRPD 测试集 · 标注复核</h1>
    <p>下列号码均来自原始标注。图片保留四角附近的原始像素，浏览器放大显示。候选字仅供复查，未写入真值或用于训练。官方计分保留全部样本，复核子集仅排除所列目标，同图其他车牌照常计分。</p>
    <main>"""
        + "".join(cards)
        + "</main></html>",
        encoding="utf8",
    )
