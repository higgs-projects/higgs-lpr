"""Trainable recognition networks. Import only for PyTorch workflows."""

from .clearlpr.net import ClearLPR
from .cnn_ctc.net import CNNCTC
from .svtr.net import SVTR

RECOGNITION_MODELS = {
    "clearlpr": ClearLPR,
    "cnn_ctc": CNNCTC,
    "svtr": SVTR,
}
