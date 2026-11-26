/** The deck layer's properties panel (v8 C2): a stand-in for a bridge, platform or building. It is drawn and checked, never exported. */
import { h } from "./dom";
import type { Geometry, Layer } from "./types";
import { act, checkField, commonSection, numField, row, section, selField } from "./props";

export function deckPanel(l: Layer, g?: Geometry): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const form = l.form as string;
  const slab = form === "slab";
  const model = (l.model ?? null) as { path: string; kind?: string; up?: string; units_m?: number } | null;
  const setModel = (c: Record<string, unknown>) => upd({ model: { ...(model ?? { path: "" }), ...c } });
  const num = (key: string, label: string, hint: string, o: { min?: number; max?: number; step?: number } = {}) =>
    row(label, numField(`deck.${key}`, l[key] as number, (v) => v !== null && upd({ [key]: v }), o), hint);
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "A virtual object: a bridge, platform or building. It is drawn and the terrain is checked against it (ground through it, too little room under it, a gap at its ends), and roads can meet or pass under it. It is never exported."),
    row("form", selField("deck.form", form, ["slab", "mesh"], (v) => upd({ form: v })), "slab: an outline with a top height. mesh: a model file placed on the map"),
    row("kind", h("input", { type: "text", "data-k": "deck.kind", value: String(l.kind ?? ""), onchange: (e: Event) => void upd({ kind: (e.target as HTMLInputElement).value }) }), "a label: bridge, platform, building..."),
  ];
  if (slab) {
    kids.push(
      row("top", selField("deck.top", l.top as string, [["flat", "one height"], ["vertices", "height per point"]], (v) => upd({ top: v })), "per-point heights are set by editing the points' third value from the agent"),
      num("top_m", "top height (m)", "height of the top above sea level"),
      num("tilt_deg", "tilt (°)", "tilts a flat top toward the azimuth", { min: -60, max: 60 }),
      num("tilt_azimuth_deg", "tilt direction (°)", "the compass direction the top descends toward", { min: 0, max: 360 }),
      num("thickness_m", "thickness (m)", "the underside is this far below the top", { min: 0 }),
    );
  } else {
    kids.push(
      row("model file", h("input", { type: "text", "data-k": "deck.model", value: model?.path ?? "", placeholder: "under the data folder", onchange: (e: Event) => void setModel({ path: (e.target as HTMLInputElement).value }) }), "an OBJ, GLB or FBX file"),
      row("up axis", selField("deck.up", model?.up ?? "", [["", "default"], "x", "y", "z"], (v) => setModel({ up: v || undefined })), "the model's up axis (default y for GLB and FBX, z for OBJ)"),
      row("units (m)", numField("deck.units", model?.units_m ?? 1, (v) => v !== null && setModel({ units_m: v }), { min: 0 }), "metres per model unit"),
      num("base_m", "base height (m)", "height of the model's lowest point above sea level"),
      num("rotation_deg", "rotation (°)", "turns the model about its up axis", { min: 0, max: 360 }),
      num("scale", "scale", "an extra scale on top of units", { min: 0 }),
    );
    if (g && (g as any).problem) kids.push(h("div", { class: "hint warn" }, String((g as any).problem)));
    if (g?.mesh?.thinned) kids.push(h("div", { class: "hint" }, `drawn thinned to ${g.mesh.triangles} triangles; the check uses them all`));
  }
  const checks = [
    num("clearance_min_m", "clearance (m)", "the least room wanted between the ground and the underside; less warns"),
    row("contact", selField("deck.contact", l.contact as string, [["none", "none"], ["ends", "ends meet the ground"], ["base", "base meets the ground"]], (v) => upd({ contact: v })), "where the deck should touch the ground; a gap there warns"),
    num("contact_tolerance_m", "contact tolerance (m)", "how far from the ground still counts as touching", { min: 0 }),
    row("opaque in 3D", checkField("deck.opaque", !!l.opaque, (v) => upd({ opaque: v })), "off: see through the deck to the ground under it"),
  ];
  return h("div", {}, commonSection(l, "Deck", upd), section("Shape", ...kids), section("Checks", ...checks));
}
