"""Compute optimistic limits from original annotations, without running a model."""

import argparse
import json
from pathlib import Path

from training.artifacts import write_json
from training.data.paths import settings
from training.recognition import ONNX_RECOGNIZERS

from . import SOURCES
from .audit import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review-html", type=Path, help="local review sheet with CRPD crops")
    parser.add_argument("--recognizer", choices=ONNX_RECOGNIZERS)
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    report = audit(
        args.root.expanduser().resolve(),
        [args.recognizer] if args.recognizer else ONNX_RECOGNIZERS,
        [args.source] if args.source else SOURCES,
    )
    if args.review_html:
        from .gallery import gallery

        gallery(args.root.expanduser().resolve(), args.review_html)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
