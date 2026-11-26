"""v7.2 A5: the files outside the project that a layer reads (guide meshes, heightmaps, reference pictures) and a stamp of each (size and modification time).

The stamps go into a layer's cache key and into the engine's check that its last evaluation is still current, so a file that is overwritten on disk is read again by the next evaluation.
"""

from __future__ import annotations

from pathlib import Path


def paths_of(project) -> list[str]:
    """The project-relative paths of every outside file the layers name."""
    out: list[str] = []
    for lay in project.layers:
        if lay["type"] == "mesh" and lay.get("source"):
            out.append(lay["source"]["path"])
        elif lay["type"] == "reference":
            if lay.get("image"):
                out.append(lay["image"]["path"])
            if lay.get("rectified"):
                out.append(lay["rectified"]["file"])
    return out


def stamp(root, rel: str) -> list | None:
    """[size, modification time in ns] of a file, None when it is missing."""
    try:
        st = (Path(root) / rel).stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def stamps(project, root) -> dict[str, list | None]:
    return {rel: stamp(root, rel) for rel in paths_of(project)}


_CACHES: list = []  # the caches of what was read from those files; each module registers its own, so this module needs no import of them


def register_cache(cache) -> None:
    _CACHES.append(cache)


def clear_all() -> None:
    """project(action="reload"): forget every guide and picture read from disk."""
    for c in _CACHES:
        c.clear()
