"""Standalone HTML: no external fonts, remote data or browser fetch requests."""

import base64
import json
from pathlib import Path

from . import MODELS, OUT, SOURCES
from .examples import LABEL, NAMES, gallery
from .summarize import summarize


def render(folder=OUT, preview=False):
    records = summarize(folder, preview)
    samples = gallery(folder)
    for key, r in samples.items():
        for field, suffix, mime in [("crop", ".png", "png"), ("scene", "-scene.jpg", "jpeg")]:
            payload = base64.b64encode((folder / (key + suffix)).read_bytes()).decode()
            r[field] = f"data:image/{mime};base64,{payload}"
    config = dict(
        records=records,
        samples=samples,
        names=NAMES,
        labels=LABEL,
        models=MODELS,
        sources=[s for s in SOURCES if (folder / f"{s}.csv").exists()],
        preview=preview,
    )
    raw = json.dumps(config, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    doc = Path(__file__).with_name("report.html").read_text()
    tmp = folder / "report.tmp"
    tmp.write_text(doc.replace("/*DATA*/", raw))
    tmp.replace(folder / "report.html")


if __name__ == "__main__":
    render()
