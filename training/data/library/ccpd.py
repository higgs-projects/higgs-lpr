"""Decode plate numbers and clockwise corners in CCPD filenames."""

from pathlib import Path

import numpy as np

PROVINCES = "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学O"
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
SYMBOLS = LETTERS + "0123456789O"


def annotation(name):
    parts = Path(name).name.split("-")
    ids = list(map(int, parts[4].split("_")))
    if len(ids) not in (7, 8) or min(ids) < 0:
        raise ValueError("Invalid CCPD vocabulary indices")
    number = PROVINCES[ids[0]] + (LETTERS + "O")[ids[1]] + "".join(SYMBOLS[i] for i in ids[2:])
    # Some mirrors replace the original x&y delimiter with x,y.
    points = np.array([list(map(int, p.split("&"))) for p in parts[3].replace(",", "&").split("_")])
    if points.shape != (4, 2):
        raise ValueError("Expected four CCPD corners")
    return {"number": number, "double_row": False, "corners": points[[2, 3, 0, 1]].tolist()}
