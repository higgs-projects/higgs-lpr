"""Upstream checkpoints. Never substitute an experiment or a client ONNX export."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.request import urlopen

from training import MODELS, file_sha256
from training.detector import INITIAL_WEIGHTS as DETECTOR_WEIGHTS
from training.recognition import CLEARLPR_WEIGHTS, CNN_CTC_WEIGHTS


class Weight(NamedTuple):
    name: str
    path: Path
    url: str
    sha256: str


GITHUB = "https://raw.githubusercontent.com/"
WEIGHTS = {
    "detector": Weight(
        "YOLO26s-Pose",
        DETECTOR_WEIGHTS,
        GITHUB
        + "we0091234/yolo26-plate/72fdaaf8b6b16115fa697f4c7f1bb101a34ae0c5/weights/yolo26s-plate-detect.pt",
        "edb14a054b36d3edc6dfc06f4a9f7fe78912b28504bfb5dd261576886c3aeb0f",
    ),
    "cnn_ctc": Weight(
        "CNN + CTC",
        CNN_CTC_WEIGHTS,
        GITHUB + "we0091234/crnn_plate_recognition/plate_color/saved_model/plate_rec_color.pth",
        "786833c12c05aaaabf62db4e1acc94a83f72891c79ad22c1809389b26d802187",
    ),
    "clearlpr": Weight(
        "ClearLPR",
        CLEARLPR_WEIGHTS,
        GITHUB + "SunlifeV/ClearLPR/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/"
        "runs/ccpd_cblprd_spatial_auxctc_20261217-222454/weights/best.pt",
        "5d3e5aeee31e4901102b823f178d9d764290822bd34d7fe838bbe27106db3abe",
    ),
    "lprnet": Weight(
        "LPRNet",
        MODELS / "reference/sirius-ai/recog_lprnet.pth",
        GITHUB + "sirius-ai/LPRNet_Pytorch/master/weights/Final_LPRNet_model.pth",
        "d1ca22ca7a251a90702a166c8ad8ce7f05acb39f5ef8055139a33d462716d1ad",
    ),
    "svtr": Weight(
        "SVTR-T",
        MODELS / "reference/PaddleOCR/svtr_t_ch.tar",
        "https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/rec_svtr_tiny_none_ctc_ch_train.tar",
        "cb0454a2fe8f30fd854868dea3785833423a2393f25e448aa3bbfb9cb29d1cdc",
    ),
}


def ensure(key, *, download=False, folder=None):
    item = WEIGHTS[key]
    path = item.path if folder is None else folder / item.path.name

    def check(candidate):
        if file_sha256(candidate) != item.sha256:
            raise ValueError(f"SHA-256 mismatch for {path}")

    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as temp, urlopen(item.url, timeout=90) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS")
            while chunk := response.read(1024**2):
                temp.write(chunk)
                if temp.tell() > 100 * 1024**2:
                    raise ValueError("Unexpected checkpoint size")
            temp.flush()
            check(Path(temp.name))
            path.hardlink_to(temp.name)
    check(path)
    return path
