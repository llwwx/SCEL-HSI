"""SCEL-HSI: lightweight hyperspectral dataset deduplication and provenance auditing tool."""

from scel_hsi.core import (
    Scene,
    audit_paths,
    cka,
    compare,
    compare_label_files,
    cube_digest,
    load_cube,
    prepare,
)
from scel_hsi.labels import compare_labels

__all__ = [
    "Scene",
    "audit_paths",
    "cka",
    "compare",
    "compare_label_files",
    "compare_labels",
    "cube_digest",
    "load_cube",
    "prepare",
]
__version__ = "0.1.0"
