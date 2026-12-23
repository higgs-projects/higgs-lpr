"""Compatibility entry for existing training/output launch scripts."""

from experiments.ocr.spatial_attention.vision.study import main, read, run_metadata, settings

# The saved spatial-04/resume-03.py imports these names before invoking main().
__all__ = ["main", "read", "run_metadata", "settings"]

if __name__ == "__main__":
    main()
