"""Paired input-data experiments for three single recognizers."""

NETWORKS = ("cnn_ctc", "spatial_attention", "svtr")
ARMS = ("B", "C", "D", "E", "F")
SOURCES = ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019", "internal")
TITLES = {"cnn_ctc": "CNN+CTC", "spatial_attention": "SpatialAttention", "svtr": "SVTR-T"}


def study_input(output, name):
    """Resolve a recorded run name without redirecting any new output writes."""
    run = output / name
    archived = output / "baselines" / name
    return archived if not run.exists() and archived.is_dir() else run
