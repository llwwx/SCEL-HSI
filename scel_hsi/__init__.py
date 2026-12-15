"""SCEL-HSI: lightweight hyperspectral dataset deduplication and provenance auditing tool."""

from scel_hsi.core import Scene, audit_paths, cka, compare, cube_digest, load_cube, prepare

__all__ = ["Scene", "audit_paths", "cka", "compare", "cube_digest", "load_cube", "prepare"]
__version__ = "0.1.0"
