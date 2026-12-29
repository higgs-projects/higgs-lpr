"""Render the common recipe's training rows at the selected recognizer's input size."""

from training.sampling.samples import select_prefixes, training_samples

from . import INPUTS

__all__ = ["select_prefixes", "training_samples", "training_crops"]


def training_crops(args, run):
    for sample in training_samples(args, run):
        yield sample.read(INPUTS[args.recognizer].size), sample.number, sample.color
