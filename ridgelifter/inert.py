"""v7.3 B2: settings that do nothing say so.

Each layer type may declare `inert(layer) -> {path: reason}`: the fields that, with THIS layer's other settings, nothing reads (a zone that is a lake ignores its op and height;
a river ignores the valley settings; a flatten zone has no height of its own). A path is dotted (`defaults.valley_depth_m`, `fill.wavelength_m`) or names a node
(`nodes[2].valley_depth_m`). `inert_check.ignored(layer)` keeps those that were set to something other than the type's default, with the value, for the warning `W_FIELD_IGNORED`;
the edit that set them still goes in."""

from __future__ import annotations


# --- the declarations, per type ---------------------------------------------------------------------------------------------------------------


def zone(layer: dict) -> dict:
    out: dict = {}
    op = layer["op"]
    if layer.get("water"):
        why = "this zone is a lake (water is set): its level comes from water.level, not from its height settings"
        out.update({"op": why, "height_m": why, "height_mode": why, "edges": why})
    elif op == "flatten":
        out["height_m"] = "a flatten zone settles to the ground blurred over smooth_radius_m; it has no height of its own"
    elif op == "mask_only":
        why = "a mask_only zone changes no height: it only marks a region"
        out.update({"height_m": why, "edges": why})
    if op not in ("flatten", "pull"):
        out["strength"] = f"strength applies to op flatten and pull; op is {op!r}"
    if op != "flatten":
        out["smooth_radius_m"] = f"smooth_radius_m applies to op flatten; op is {op!r}"
    if op != "pull":
        out["keep_detail_m"] = f"keep_detail_m applies to op pull; op is {op!r}"
    if not layer.get("tilt_deg"):
        out["tilt_azimuth_deg"] = "tilt_deg is 0, so there is no tilt to point anywhere"
    if layer.get("height_mode") == "absolute":
        out["relative_to"] = "height_mode is absolute: the height is not measured from the ground below"
    fill = layer.get("fill") or {}
    if fill.get("type") in ("flat", "dome") and not fill.get("roughness_m"):
        out["fill.wavelength_m"] = "wavelength_m is the size of the roughness; roughness_m is 0, so there is none"
    return out


def island(layer: dict) -> dict:
    fill = layer.get("fill") or {}
    if fill.get("type") in ("flat", "dome") and not fill.get("roughness_m"):
        return {"fill.wavelength_m": "wavelength_m is the size of the roughness; roughness_m is 0, so there is none"}
    return {}


def network(layer: dict) -> dict:
    out: dict = {}
    kind = layer.get("kind", "river")
    if kind != "canyon":
        why = f"the valley settings shape a canyon; this network is a {kind}"
        out.update({f"defaults.valley_{k}": why for k in ("depth_m", "width_m", "wall_m", "profile")})
        for i, n in enumerate(layer.get("nodes") or []):
            out[f"nodes[{i}].valley_depth_m"] = why
    if kind != "path":
        why = f"max_grade and mode shape a path; this network is a {kind}"
        out.update({"defaults.max_grade": why, "defaults.mode": why})
    return out


def land(layer: dict) -> dict:
    out: dict = {}
    if layer["edge"] == "open":
        why = "edge is 'open': the map edge does nothing"
        out.update({"edge_m": why, "edge_height_m": why, "edge_depth_m": why})
    elif layer["edge"] == "fade":
        out["edge_depth_m"] = "edge_depth_m applies to edge 'sea'; edge is 'fade'"
    else:
        out["edge_height_m"] = "edge_height_m applies to edge 'fade'; edge is 'sea'"
    if layer["noise"] != "warped":
        out["warp_m"] = f"warp_m applies to noise 'warped'; noise is {layer['noise']!r}"
    if layer["mode"] == "add":
        out["base_m"] = "base_m is the mean height in mode 'set'; mode is 'add' (the noise is added to the ground)"
    return out


def relief(layer: dict) -> dict:
    if layer["band"] == "bandpass":
        return {"band_m": "band 'bandpass' uses bandpass_m, not band_m"}
    return {"bandpass_m": f"bandpass_m applies to band 'bandpass'; band is {layer['band']!r}"}
