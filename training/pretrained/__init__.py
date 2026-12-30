"""Upstream checkpoints. Never substitute an experiment or a client ONNX export."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.request import urlopen

from training import PRETRAINED, file_sha256


class Weight(NamedTuple):
    name: str
    filename: str
    url: str
    sha256: str


GITHUB = "https://raw.githubusercontent.com/"
WEIGHTS = {
    "detector": Weight(
        "YOLO26s-Pose",
        "detector.pt",
        GITHUB
        + "we0091234/yolo26-plate/72fdaaf8b6b16115fa697f4c7f1bb101a34ae0c5/weights/yolo26s-plate-detect.pt",
        "edb14a054b36d3edc6dfc06f4a9f7fe78912b28504bfb5dd261576886c3aeb0f",
    ),
    "cnn_ctc": Weight(
        "CNN + CTC",
        "recog_cnn_ctc.pt",
        GITHUB + "we0091234/crnn_plate_recognition/plate_color/saved_model/plate_rec_color.pth",
        "786833c12c05aaaabf62db4e1acc94a83f72891c79ad22c1809389b26d802187",
    ),
    "spatial_attention": Weight(
        "ClearLPR",
        "recog_spatial_attention.pt",
        GITHUB + "SunlifeV/ClearLPR/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/"
        "runs/ccpd_cblprd_spatial_auxctc_20261217-222454/weights/best.pt",
        "5d3e5aeee31e4901102b823f178d9d764290822bd34d7fe838bbe27106db3abe",
    ),
    "lprnet": Weight(
        "LPRNet",
        "recog_lprnet.pth",
        GITHUB + "sirius-ai/LPRNet_Pytorch/master/weights/Final_LPRNet_model.pth",
        "d1ca22ca7a251a90702a166c8ad8ce7f05acb39f5ef8055139a33d462716d1ad",
    ),
    "svtr": Weight(
        "SVTR-T",
        "svtr_t_ch.tar",
        "https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/rec_svtr_tiny_none_ctc_ch_train.tar",
        "cb0454a2fe8f30fd854868dea3785833423a2393f25e448aa3bbfb9cb29d1cdc",
    ),
}


def ensure(key, *, download=False, folder=PRETRAINED):
    item = WEIGHTS[key]
    path = folder / item.filename

    def check(candidate):
        if file_sha256(candidate) != item.sha256:
            raise ValueError(f"SHA-256 mismatch for {item.filename}")

    if not path.exists() and download:
        with NamedTemporaryFile(dir=folder) as temp, urlopen(item.url, timeout=90) as response:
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
