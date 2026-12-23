"""Shared paths and model interface for training and offline inference."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRETRAINED = ROOT / "pretrained"
OUTPUT = ROOT / "output"
MODELS = ROOT.parent / "models"
ALPHABET = "#京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新警学挂港澳使领民航应急临试超农WJIOABCDEFGHKLMNPQRSTUVXYZ0123456789"
COLORS = ["黑", "蓝", "绿", "白", "黄"]
PROVINCES = ALPHABET[1 : ALPHABET.index("警")]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        # Builds can use the system Python 3.9 without installing the training environment.
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()
