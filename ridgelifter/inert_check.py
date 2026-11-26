"""v7.3 B2: which inert settings (ridgelifter/inert.py) hold a value other than the default: the content of the warning W_FIELD_IGNORED."""

from __future__ import annotations

import copy
import functools
import re

from ridgelifter import registry
from ridgelifter.layers.network_norm import network_defaults
from ridgelifter.model import default_layer, normalise_layer
from ridgelifter.model_fill import _fill_defaults

_NODE = re.compile(r"^nodes\[(\d+)\]\.(\w+)$")
_MISSING = object()


def _get(d, path: str):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return _MISSING
        cur = cur[k]
    return cur


def _value(layer: dict, path: str):
    m = _NODE.match(path)
    if m:
        nodes = layer.get("nodes") or []
        i = int(m.group(1))
        return nodes[i].get(m.group(2)) if i < len(nodes) else None
    return _get(layer, path)


@functools.lru_cache(maxsize=None)
def _normalised_default(type_: str, kind: str) -> dict:
    """The type's default layer as the model stores it (nested settings completed), so a value is compared with what a new layer really holds."""
    d = default_layer(type_)
    d["name"] = "default"
    if type_ == "network":
        d["kind"] = kind
        d["defaults"] = network_defaults(kind)
    return normalise_layer(d)


def _defaults_of(layer: dict, path: str) -> list:
    """What `path` holds in a layer nobody has touched. A fill's fields have two: the layer type's own default fill (an island's flat fill has wavelength 400) and the fill type's."""
    if _NODE.match(path):
        return [None]
    own = _get(_normalised_default(layer["type"], layer.get("kind", "")), path)
    if path.startswith("fill."):
        return [own, _fill_defaults(layer["fill"]["type"]).get(path[5:], _MISSING)]
    return [own]


def ignored(layer: dict) -> list[dict]:
    """[{field, value, reason}] for every inert field of `layer` that holds a non-default value."""
    t = registry.get(layer["type"])
    if t.inert is None:
        return []
    out = []
    for path, reason in t.inert(layer).items():
        v = _value(layer, path)
        if v is _MISSING or v is None:
            continue
        if v in _defaults_of(layer, path):
            continue
        out.append({"field": path, "value": copy.deepcopy(v), "reason": reason})
    return out


