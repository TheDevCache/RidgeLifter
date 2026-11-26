import { paletteRow } from "./palette";
import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { clear, debounce, h, toast } from "./dom";
import { refresh } from "./refresh";
import { S, changed, colourOf, layerById, onChange } from "./store";
import type { Geometry, Layer } from "./types";

import { referencePanel } from "./refui";
import { profileSection, reverseButton, safetySection, vertexSection } from "./selection_ui";
import { linePanel } from "./lineui";
import { deckPanel } from "./deckui";
import { meshPanel, ridgePanel, shorePanel, spotsPanel, w2Section } from "./feature_panels";
import { dunesPanel } from "./dunesui";
import { basePanel } from "./baseui";
import { landPanel } from "./landui";
import { reliefPanel } from "./reliefui";
import { riverPanel } from "./river_ui";
const root = () => document.getElementById("props")!;

export async function act<K extends ToolName>(tool: K, args: ToolArgs[K]): Promise<boolean> {
  try {
    await call(tool, args);
    return true;
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh(); // put the form back to what the document says
    return false;
  }
}

// ----------------------------------------------------------------------------- field builders

export function row(label: string, control: HTMLElement, hint?: string): HTMLElement {
  return h("label", { class: "prow", title: hint ?? "" }, h("span", {}, label), control);
}

export function numField(key: string, value: number | null | undefined, commit: (v: number | null) => void, o: { step?: number; min?: number; max?: number; nullable?: boolean; placeholder?: string } = {}): HTMLInputElement {
  const el = h("input", { type: "number", "data-k": key, value: value === null || value === undefined ? "" : String(value), step: o.step ?? "any", placeholder: o.placeholder ?? "" });
  if (o.min !== undefined) el.min = String(o.min);
  if (o.max !== undefined) el.max = String(o.max);
  el.addEventListener("change", () => {
    if (el.value === "") return o.nullable ? commit(null) : undefined;
    const v = Number(el.value);
    if (Number.isFinite(v)) commit(v);
  });
  return el;
}

export function selField(key: string, value: string, options: (string | [string, string])[], commit: (v: string) => void): HTMLSelectElement {
  const el = h("select", { "data-k": key });
  for (const o of options) {
    const [v, t] = Array.isArray(o) ? o : [o, o];
    el.append(h("option", { value: v, selected: v === value }, t));
  }
  el.addEventListener("change", () => commit(el.value));
  return el;
}

/** v6 X2: a layer's own gully settings ({} = the world default, world.detail.gullies). Empty a field to go back to it. */
export function gullyRows(l: Layer, upd: (c: Record<string, unknown>) => void): HTMLElement[] {
  const g = ((l as any).gullies ?? {}) as { density?: number; depth_m?: number };
  const wd = ((S.project!.world as any).detail?.gullies ?? {}) as { density?: number; depth_m?: number };
  return [
    row("gully density", numField("gullies.density", g.density ?? null, (v) => upd({ gullies: { density: v } }), { nullable: true, placeholder: String(wd.density ?? 0), min: 0, max: 1, step: 0.05 }), "0 none … 1 many: channels cut into the finished ground where water would gather (World panel sets the default; 0 there = off)"),
    row("gully depth (m)", numField("gullies.depth_m", g.depth_m ?? null, (v) => upd({ gullies: { depth_m: v } }), { nullable: true, placeholder: String(wd.depth_m ?? 6), min: 0, step: 1 }), "depth of a channel draining 10 ha; smaller catchments are shallower"),
  ];
}

export function checkField(key: string, value: boolean, commit: (v: boolean) => void): HTMLInputElement {
  const el = h("input", { type: "checkbox", "data-k": key, checked: value });
  el.addEventListener("change", () => commit(el.checked));
  return el;
}

export function textField(key: string, value: string, commit: (v: string) => void): HTMLInputElement {
  const el = h("input", { type: "text", "data-k": key, value });
  el.addEventListener("change", () => commit(el.value));
  return el;
}

export function section(title: string, ...kids: (Node | null)[]): HTMLElement {
  return h("section", { class: "psec" }, h("h4", {}, title), ...kids);
}

// ----------------------------------------------------------------------------- profile picker with a curve preview

interface Profile {
  type: string;
  [k: string]: any;
}

function drawCurve(canvas: HTMLCanvasElement, pts: number[][], coast: boolean): void {
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#15181d";
  g.fillRect(0, 0, W, H);
  if (!pts.length) return;
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  let y0 = Math.min(...ys, coast ? 0 : 0);
  let y1 = Math.max(...ys);
  if (y1 - y0 < 1) y1 = y0 + 1;
  const pad = 6;
  const X = (x: number) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * pad);
  const Y = (y: number) => H - pad - ((y - y0) / (y1 - y0)) * (H - 2 * pad);
  if (coast) {
    g.strokeStyle = "#3b6ea8"; // sea level
    g.setLineDash([3, 3]);
    g.beginPath();
    g.moveTo(pad, Y(0));
    g.lineTo(W - pad, Y(0));
    g.stroke();
    g.setLineDash([]);
  }
  g.strokeStyle = "#ffcf4a";
  g.lineWidth = 2;
  g.beginPath();
  pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))));
  g.stroke();
  g.fillStyle = "#9aa";
  g.font = "10px sans-serif";
  g.fillText(coast ? `${x0.toFixed(0)} m inland ... ${x1.toFixed(0)} m seaward` : `0 ... ${x1.toFixed(0)} m out`, pad, 11);
}

/** A profile editor: type dropdown, one input per parameter (built from the engine's schema), and a live cross-section. */
function profilePicker(initial: Profile, coast: boolean, onApply: ((p: Profile) => void) | null, layerKey: string): HTMLElement {
  const schema = S.schema!;
  const table = coast ? schema.coast_profiles : schema.edge_profiles;
  const state: Profile = { ...initial };
  const box = h("div", { class: "profile" });
  const canvas = h("canvas", { width: 230, height: 92 });
  const params = h("div", { class: "pparams" });
  const refreshPreview = debounce(async () => {
    try {
      const r = await call<{ points: number[][] }>("sample", { at: "edge_profile", args: { profile: state, coast, drop_m: 100, top_m: 40 } });
      drawCurve(canvas, r.points, coast);
    } catch (e) {
      drawCurve(canvas, [], coast);
      canvas.title = e instanceof ApiError ? e.message : String(e);
    }
  }, 120);
  const build = () => {
    clear(params);
    const defs = table[state.type] ?? {};
    for (const [k, dv] of Object.entries(defs)) {
      const cur = state[k] ?? dv;
      if (k === "curve") {
        const ta = h("textarea", { rows: 2, "data-k": `${layerKey}.${k}`, value: JSON.stringify(cur) });
        ta.addEventListener("change", () => {
          try {
            state[k] = JSON.parse(ta.value);
            refreshPreview();
          } catch {
            toast("curve must be JSON like [[0,0],[0.5,0.8],[1,1]]", "error");
          }
        });
        params.append(row("curve [t, drop]", ta, "points from the top (t = 0, drop = 0) to the foot (t = 1, drop = 1)"));
      } else {
        params.append(
          row(k, numField(`${layerKey}.${k}`, cur as number | null, (v) => {
            if (v === null) delete state[k];
            else state[k] = v;
            refreshPreview();
          }, { nullable: dv === null, placeholder: dv === null ? "default" : "" })),
        );
      }
    }
  };
  const typeSel = selField(`${layerKey}.type`, state.type, Object.keys(table), (t) => {
    // keep the shared run width when switching between zone profiles
    const keep: Profile = { type: t };
    if (!coast && state.width_m !== undefined) keep.width_m = state.width_m;
    for (const k of Object.keys(state)) delete state[k];
    Object.assign(state, keep);
    build();
    refreshPreview();
  });
  box.append(row("profile", typeSel), canvas, params);
  if (onApply) box.append(h("button", { class: "primary", onclick: () => onApply({ ...state }) }, "Apply"));
  build();
  refreshPreview();
  return box;
}

// ----------------------------------------------------------------------------- generic parameter fields

/** One input per parameter of a defaults dict (numbers, nullable numbers, booleans, lists / objects as JSON, text, and enumerated strings). */
function valueFields(prefix: string, defaults: Record<string, any>, cur: Record<string, any>, commit: (patch: Record<string, any>) => void, skip: string[] = [], enums: Record<string, string[]> = {}): HTMLElement[] {
  const out: HTMLElement[] = [];
  for (const [k, dv] of Object.entries(defaults)) {
    if (skip.includes(k)) continue;
    const v = cur[k] !== undefined ? cur[k] : dv;
    const key = `${prefix}.${k}`;
    if (enums[k]) out.push(row(k, selField(key, String(v), enums[k], (x) => commit({ [k]: x }))));
    else if (typeof dv === "boolean") out.push(row(k, checkField(key, !!v, (x) => commit({ [k]: x }))));
    else if (typeof dv === "number") out.push(row(k, numField(key, v as number, (x) => x !== null && commit({ [k]: x }))));
    else if (typeof dv === "string") out.push(row(k, textField(key, String(v), (x) => commit({ [k]: x }))));
    else if (dv === null && (v === null || typeof v === "number")) out.push(row(k, numField(key, v as number | null, (x) => commit({ [k]: x }), { nullable: true, placeholder: "none" })));
    else {
      const ta = h("textarea", { rows: 2, "data-k": key, value: v === null ? "" : JSON.stringify(v) });
      ta.addEventListener("change", () => {
        const s = ta.value.trim();
        if (!s) return commit({ [k]: null });
        try {
          commit({ [k]: JSON.parse(s) });
        } catch {
          toast(`${k} must be JSON`, "error");
        }
      });
      out.push(row(k, ta));
    }
  }
  return out;
}

export function commonSection(l: Layer, title: string, upd: (c: Record<string, unknown>) => Promise<boolean>): HTMLElement {
  return section(title,
    h("div", { class: "ltitle" }, h("span", { class: "swatch", style: { background: colourOf(l.id) } }), textField("name", l.name, (v) => v.trim() && upd({ name: v.trim() }))),
    row("visible", checkField("visible", l.visible, (v) => upd({ visible: v }))),
    row("locked", checkField("locked", l.locked, (v) => upd({ locked: v }))),
    row("group", textField("group", l.group ?? "", (v) => upd({ group: v.trim() || null }))),
    row("notes", h("textarea", { rows: 2, "data-k": "notes", value: l.notes, onchange: (e: Event) => upd({ notes: (e.target as HTMLTextAreaElement).value }) })),
  );
}

// ----------------------------------------------------------------------------- hill

function partitionPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const lines = ((l.lines as { id: string; points: unknown[] }[]) ?? []);
  const cells = g?.cells ?? [];
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "Draw borders with the Border tool (D). Borders end on other borders or the coast (within the snap distance) and cut the island into cells. Make a zone from a cell and it shares its borders with its neighbours: move a border and both sides follow."),
    row("snap (m)", numField("snap_m", l.snap_m as number, (v) => v !== null && upd({ snap_m: v }), { min: 0 }), "loose ends within this distance of another border or the coast are joined to it"),
  ];
  if (g?.problem) kids.push(h("div", { class: "hint warn" }, g.problem));
  for (const o of g?.orphans ?? []) kids.push(h("div", { class: "hint warn" }, `Cell ${o} has no region any more.`, h("button", { onclick: () => void act("remove_item", { layer: l.id, path: `cell_labels[${o}]` }) }, "Forget it")));
  const lineKids: (Node | null)[] = lines.map((ln) => h("div", { class: "btnrow" }, h("span", {}, `${ln.id}: ${ln.points.length} points`), h("button", { class: "danger", title: "delete this border (the two cells beside it merge)", onclick: () => void act("remove_item", { layer: l.id, path: `lines[${ln.id}]` }) }, "Delete")));
  const cellKids: (Node | null)[] = cells.map((c) => h("div", { class: "btnrow" },
    h("span", { title: `${c.area_km2} km²` }, `${c.label ?? "?"} · ${c.area_km2} km²${c.zone ? ` · zone ${c.zone}` : ""}`),
    c.label && !c.zone ? h("button", { title: "make a zone whose footprint is this cell", onclick: () => void act("add_layer", { type: "zone", name: `${l.name} ${c.label}`, props: { partition: l.id, cell: String(c.label), height_m: 40 }, reason: `made a zone from cell ${c.label}` }) }, "Make zone") : null,
  ));
  return h("div", {},
    commonSection(l, "Partition", upd),
    section("Borders", ...kids, ...lineKids),
    section(`Cells (${cells.length})`, ...(cellKids.length ? cellKids : [h("div", { class: "hint" }, "No cells yet: draw borders that cross the island.")])),
  );
}

function markupLayerPanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const items = (l.items as { status: string }[]) ?? [];
  return h("div", {},
    commonSection(l, "Markup layer", upd),
    section("Markup",
      row("purpose", selField("mk.purpose", l.purpose as string, ["notes", "proposal", "pins"], (v) => upd({ purpose: v })), "notes: the person's drawings; proposal: the agent's suggestions; pins: numbered notes"),
      row("colour", paletteRow(String(l.colour), (c) => void upd({ colour: c })), "the default colour of new strokes on this layer; each stroke keeps its own"),
      row("author", h("span", {}, String(l.author))),
      h("div", { class: "hint" }, `${items.length} item(s): ${items.filter((i) => i.status === "open").length} open, ${items.filter((i) => i.status === "done").length} done. Markup never changes the terrain; see the Markup tab to answer items.`),
      h("div", { class: "btnrow" }, h("button", { onclick: () => void act("markup", { action: "remove", args: { layer: l.id, status: "done" } }) }, "Clear done items")),
    ),
  );
}

function hillPanel(l: Layer): HTMLElement {
  const S_ = S.schema!;
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const wrap = h("div", {});
  wrap.append(commonSection(l, "Hill", upd));
  const prof = l.profile as { type: string; [k: string]: any };
  const comb = "max";
  wrap.append(
    section("Footprint",
      h("div", { class: "hint" }, "Drag the diamond to move the hill, the orange square to resize it. radius_m is the radius of a circle with the same area as the footprint."),
      row("radius (m)", numField("radius_m", l.radius_m, (v) => v !== null && upd({ radius_m: v }), { min: 10 })),
      row("elongation", numField("elongation", l.elongation, (v) => v !== null && upd({ elongation: v }), { min: 1, max: 20, step: 0.1 })),
      row("rotation (°)", numField("rotation_deg", l.rotation_deg, (v) => v !== null && upd({ rotation_deg: v })), "compass bearing of the long axis: 0 north, 90 east"),
      row("asymmetry", numField("asymmetry", l.asymmetry, (v) => v !== null && upd({ asymmetry: v }), { min: -1, max: 1, step: 0.05 }), "shifts the peak toward one end: a gentle long side and a steep short side"),
    ),
    section("Height",
      row("height (m)", numField("height_m", l.height_m, (v) => v !== null && upd({ height_m: v }))),
      row("height mode", selField("height_mode", l.height_mode, ["relative", "absolute"], (v) => upd({ height_mode: v })), "relative: above the ground at the centre; absolute: metres above sea level"),
      row("combine", selField("combine", l.combine ?? "", [["", `default (${comb})`], ...S_.combines], (v) => upd({ combine: v || null })), "max keeps the higher of hill and ground; add lays the relief on the slope"),
      row("crisp", checkField("crisp", !!l.crisp, (v) => upd({ crisp: v })), "no detail noise or erosion on the hill: keeps a sharp shape"),
      evalInfo(l),
    ),
    section("Profile",
      row("profile", selField("profile.type", prof.type, Object.keys(S_.hill_profiles), (v) => upd({ profile: { type: v } }))),
      ...valueFields("profile", S_.hill_profiles[prof.type] ?? {}, prof, (patch) => upd({ profile: patch }), ["type"]),
    ),
    section("Detail",
      row("noise scale", numField("noise_scale", l.noise_scale, (v) => v !== null && upd({ noise_scale: v }), { min: 0, step: 0.1 })),
      ...gullyRows(l, upd),
      row("erosion scale", numField("erosion_scale", l.erosion_scale, (v) => v !== null && upd({ erosion_scale: v }), { min: 0, step: 0.1 })),
      row("roughness (m)", numField("roughness_m", l.roughness_m, (v) => v !== null && upd({ roughness_m: v }), { min: 0 })),
      row("wavelength (m)", numField("wavelength_m", l.wavelength_m, (v) => v !== null && upd({ wavelength_m: v }), { min: 5 })),
    ),
  );
  return wrap;
}

// ----------------------------------------------------------------------------- network (rivers, canyons, paths)

function networkPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const kind = l.kind as string;
  if (kind !== "path") return riverPanel(l, g);
  const S_ = S.schema!;
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const wrap = h("div", {});
  wrap.append(commonSection(l, "Path", upd));
  const dflt = S_.network.defaults.path;
  const cur = l.defaults ?? {};
  const setD = (k: string, v: unknown) => upd({ defaults: { [k]: v } });
  wrap.append(
    section("Path (defaults for every node)",
      h("div", { class: "hint" }, "A path follows the ground, holding max_grade by cutting and filling."),
      row("width (m)", numField("defaults.width_m", cur.width_m as number | null, (v) => v !== null && setD("width_m", v), { min: 0, placeholder: String(dflt.width_m ?? "") })),
      row("bank width (m)", numField("defaults.bank_width_m", cur.bank_width_m as number | null, (v) => v !== null && setD("bank_width_m", v), { min: 0, placeholder: String(dflt.bank_width_m ?? "") })),
      row("max grade", numField("defaults.max_grade", cur.max_grade as number | null, (v) => v !== null && setD("max_grade", v), { min: 0, step: 0.01, placeholder: String(dflt.max_grade ?? "") })),
      row("mode", selField("defaults.mode", String(cur.mode ?? dflt.mode), S_.network.path_modes, (v) => setD("mode", v))),
    ),
    section("Behaviour",
      row("smooth", checkField("smooth", !!l.smooth, (v) => upd({ smooth: v })), "round the polyline with a spline"),
      row("snap tolerance (m)", numField("snap_tolerance_m", l.snap_tolerance_m, (v) => v !== null && upd({ snap_tolerance_m: v }), { min: 0 })),
      row("paint surface", selField("surface", l.surface === null || l.surface === undefined ? "" : String(l.surface), [["", "none"], ...S_.paint.surfaces], (v) => upd({ surface: v || null })), "paints this surface along the path"),
      evalInfo(l),
    ),
  );
  const nodes = (l.nodes ?? []) as { id: string; [k: string]: any }[];
  const sel = nodes.find((n) => n.id === S.selectedNode);
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "Drag a node on the map to move it; drag a pale midpoint to add a node; Alt-click a node to delete it; click a node to select it."),
    h("div", { class: "nodes" }, ...nodes.map((n) => h("button", { class: n.id === S.selectedNode ? "on" : "", "data-node": n.id, onclick: () => { S.selectedNode = n.id === S.selectedNode ? null : n.id; changed("selection"); } }, n.id))),
  ];
  if (sel) {
    kids.push(h("div", { class: "sub" }, `Node ${sel.id}: empty = inherit the defaults`));
    for (const k of S_.network.node_fields.path ?? []) {
      kids.push(row(k, numField(`node.${k}`, sel[k] as number | null | undefined, (v) => act("update_item", { layer: l.id, path: `nodes[${sel.id}]`, value: v === null ? { clear: [k] } : { props: { [k]: v } } }), { nullable: true, placeholder: String(cur[k] ?? dflt[k] ?? "") })));
    }
    kids.push(h("button", { class: "danger", onclick: () => { S.selectedNode = null; void act("remove_item", { layer: l.id, path: `nodes[${sel.id}]`, bridge: true }); } }, "Remove node"));
  }
  wrap.append(section("Nodes", ...kids), reverseButton(l));
  return wrap;
}

function lakeRows(w: Record<string, any>, set: (patch: Record<string, unknown>) => Promise<boolean>): HTMLElement[] {
  const n = (k: string, label: string, hint: string, o: { min?: number; max?: number; step?: number; nullable?: boolean } = {}) =>
    row(label, numField(`water.${k}`, w[k] as number | null, (v) => (v !== null || o.nullable) && void set({ [k]: v }), { min: o.min ?? 0, max: o.max, step: o.step, nullable: o.nullable }), hint);
  const sh = (k: string, label: string, names: string[]) => row(label, selField(`water.${k}`, String(w[k]), names, (v) => set({ [k]: v })));
  const S_ = S.schema!.network;
  return [
    h("div", { class: "sub" }, "Lake bed: a shelf, then a drop-off to the deep floor (all measured from the water)"),
    n("shelf_width_m", "shelf width (m)", "how far the gentle shallows run out from the shore"),
    n("shelf_depth_m", "shelf depth (m)", "how deep the water is where the shelf ends"),
    n("dropoff_deg", "drop-off angle (°)", "the slope below the shelf", { min: 5, max: 85 }),
    n("max_depth_m", "max depth (m)", "the deepest floor", { min: 0.1 }),
    n("variation", "variation", "0 = a smooth floor, 1 = very lumpy", { max: 1, step: 0.05 }),
    h("div", { class: "sub" }, "Shore and approach (outside the water's edge)"),
    n("shore_height_m", "shore height (m)", "the shore stands this far above the water"),
    n("shore_width_m", "shore width (m)", "the flat shore"),
    sh("shore_shape", "shore shape", S_.bank_shapes),
    n("approach_width_m", "approach width (m)", "from the shore up to the surrounding ground"),
    n("approach_deg", "approach angle (°)", "instead of a width; empty = use the width", { min: 5, max: 89, nullable: true }),
    sh("approach_shape", "approach shape", S_.approach_shapes),
    n("approach_fade_m", "approach fade (m)", "how far the cut blends into the ground"),
  ];
}

// ----------------------------------------------------------------------------- paint

function paintPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const S_ = S.schema!;
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const wrap = h("div", {});
  wrap.append(commonSection(l, "Paint", upd));
  const rule = l.rule as Record<string, number | null> | null;
  const nPts = l.shape?.points?.length ?? 0;
  wrap.append(
    section("Surface",
      row("surface", selField("surface", String(l.surface), S_.paint.surfaces, (v) => upd({ surface: v }))),
      row("feather (m)", numField("feather_m", l.feather_m, (v) => v !== null && upd({ feather_m: v }), { min: 0 }), "how far the edge blends; the surface id is decided at 50%, the colour map blends"),
      row("opacity", numField("opacity", l.opacity, (v) => v !== null && upd({ opacity: v }), { min: 0, max: 1, step: 0.05 })),
      h("div", { class: "hint" }, `${nPts >= 3 ? `polygon of ${nPts} points` : "no polygon"}, ${l.strokes.length} brush stroke(s). Later paint wins over earlier paint. ${rule ? "The rule below also limits where it applies." : ""}`),
      l.strokes.length ? h("button", { onclick: () => upd({ strokes: [] }, "cleared the brush strokes") }, "Clear strokes") : null,
      evalInfo(l),
    ),
    section("Detail inside it",
      row("noise scale", numField("noise_scale", l.noise_scale, (v) => v !== null && upd({ noise_scale: v }), { min: 0, step: 0.1 }), "multiplies the detail noise: 0.2 a calm meadow, 2 rough scree"),
      ...gullyRows(l, upd),
      row("erosion scale", numField("erosion_scale", l.erosion_scale, (v) => v !== null && upd({ erosion_scale: v }), { min: 0, step: 0.1 })),
      row("roughness (m)", numField("roughness_m", l.roughness_m, (v) => v !== null && upd({ roughness_m: v }), { min: 0 })),
    ),
  );
  const ruleKids: (Node | null)[] = [h("div", { class: "hint" }, "A rule paints by altitude (metres above sea level), slope and aspect on the FINISHED ground. Switch the view to Finished to see it.")];
  if (!rule) ruleKids.push(h("button", { onclick: () => upd({ rule: { above_m: 100 } }, "added an altitude rule") }, "Add a rule"));
  else {
    for (const k of Object.keys(S_.paint.rule_fields)) {
      ruleKids.push(row(k, numField(`rule.${k}`, rule[k], (v) => upd({ rule: { [k]: v } }), { nullable: !k.startsWith("soft"), placeholder: "off" })));
    }
    ruleKids.push(h("button", { class: "danger", onclick: () => upd({ rule: null }, "removed the rule") }, "Remove the rule"));
  }
  wrap.append(section("Rule", ...ruleKids));
  return wrap;
}

// ----------------------------------------------------------------------------- the panel

let evalCache: { id: string; version: number; info: any } | null = null;

function worldPanel(): HTMLElement {
  const p = S.project!;
  const w = p.world;
  const ext = (w.resolution - 1) * w.metres_per_pixel;
  const set = (changes: Record<string, unknown>) => act("project", { action: "world", args: { changes } });
  return h("div", {},
    section("World",
      row("resolution", selField("w.res", String(w.resolution), ["257", "513", "1009", "2017", "4033"].includes(String(w.resolution)) ? ["257", "513", "1009", "2017", "4033"] : [String(w.resolution), "257", "513", "1009", "2017", "4033"], (v) => set({ resolution: Number(v) })), "grid samples per side"),
      row("metres / pixel", numField("w.mpp", w.metres_per_pixel, (v) => set({ metres_per_pixel: v }), { min: 0.5 })),
      row("sea level (m)", numField("w.sea", w.sea_level_m, (v) => set({ sea_level_m: v }))),
      row("max elevation (m)", numField("w.max", w.max_elevation_m, (v) => set({ max_elevation_m: v }))),
      row("seed", numField("w.seed", w.seed, (v) => set({ seed: v }), { step: 1 })),
      row("sea", checkField("w.hassea", w.sea !== false, (v) => set({ sea: v })), "off: an inland map, no coast and no sea"),
      h("div", { class: "hint" }, `The map is ${(ext / 1000).toFixed(2)} km square. Layer shapes are stored in metres: changing resolution alone keeps the map's size (the same map, coarser or finer); changing metres/pixel alone changes the map size.`),
    ),
    borderSection(),
    detailSection(),
    w2Section(),
    safetySection(),
    exportSection(),
    h("div", { class: "hint" }, "Select a layer in the list or on the map to edit it."),
  );
}

const openSecs = new Set<string>();

/** world.border: a strip round the map edge, level (flatten) or sloping to the edge (fade), so the map joins whatever lies beyond it. */
function borderSection(): HTMLElement {
  const b = S.project!.world.border ?? { width_m: 0, mode: "flatten", height_m: null, feather_m: 0 };
  const set = (changes: Record<string, unknown>) => act("project", { action: "world", args: { changes: { border: changes } } });
  return section("Border",
    row("width (m)", numField("w.b.w", b.width_m, (v) => set({ width_m: v ?? 0 }), { min: 0 }), "0 = no border"),
    row("mode", selField("w.b.mode", b.mode, [["flatten", "flatten: level strip"], ["fade", "fade: slope to the edge"]], (v) => set({ mode: v }))),
    row("height (m)", numField("w.b.h", b.height_m, (v) => set({ height_m: v }), { nullable: true, placeholder: "sea level" }), "empty = sea level"),
    row("feather (m)", numField("w.b.f", b.feather_m, (v) => set({ feather_m: v ?? 0 }), { min: 0 }), "flatten: how far further in the ground joins the strip"),
  );
}

/** The finishing pass's settings (world.detail): noise, erosion, water. An emptied field goes back to its default. */
function detailSection(): HTMLElement {
  const S_ = S.schema!;
  const cur = (S.project!.world as any).detail ?? {};
  const kids: HTMLElement[] = [h("div", { class: "hint" }, "Applied on top of the layers when the result is finished (the Finished view and export). Empty = default.")];
  for (const sec of ["noise", "erosion", "water"]) {
    const defs = S_.detail?.[sec] ?? {};
    const body: HTMLElement[] = [];
    for (const [k, d] of Object.entries(defs)) {
      const v = cur[sec]?.[k];
      const key = `detail.${sec}.${k}`;
      const set = (x: unknown) => act("project", { action: "world", args: { changes: { detail: { [sec]: { [k]: x } } } } });
      if (typeof d.default === "boolean") body.push(row(k, checkField(key, v === undefined ? (d.default as boolean) : !!v, (x) => set(x))));
      else body.push(row(k, numField(key, v ?? null, (x) => set(x), { nullable: true, placeholder: String(d.default), min: d.min, max: d.max, step: d.step })));
    }
    const det = h("details", { "data-sec": sec }, h("summary", {}, sec), ...body) as HTMLDetailsElement;
    det.open = openSecs.has(sec); // the panel is rebuilt after every edit: keep what the user had open
    det.addEventListener("toggle", () => (det.open ? openSecs.add(sec) : openSecs.delete(sec)));
    kids.push(det);
  }
  const gd = S_.detail?.gullies ?? {};
  const gbody: HTMLElement[] = [h("div", { class: "hint" }, "Channels cut into the ground before erosion, where water would gather. Density 0 = none (the default); a ridge, zone or hill can ask for its own.")];
  for (const [k, d] of Object.entries(gd)) {
    const v = cur.gullies?.[k];
    gbody.push(row(k, numField(`detail.gullies.${k}`, v ?? null, (x) => act("project", { action: "world", args: { changes: { detail: { gullies: { [k]: x } } } } }), { nullable: true, placeholder: String(d.default), min: d.min, max: d.max, step: d.step })));
  }
  const gdet = h("details", { "data-sec": "gullies" }, h("summary", {}, "gullies"), ...gbody) as HTMLDetailsElement;
  gdet.open = openSecs.has("gullies");
  gdet.addEventListener("toggle", () => (gdet.open ? openSecs.add("gullies") : openSecs.delete("gullies")));
  kids.push(gdet);
  return section("Finishing", ...kids);
}

function exportSection(): HTMLElement {
  const w = S.project!.world;
  const resSel = selField("export.res", "", [["", `editing grid (${w.resolution})`], "1009", "2017", "4033"], () => undefined);
  return section("Export",
    h("div", { class: "hint" }, "Writes heightmap, water surface, masks, surface colour and metadata to the generator's out/export folder."),
    row("resolution", resSel, "the extent in metres is kept, so the same island comes out on a finer grid"),
    h("div", { class: "btnrow" },
      h("button", { class: "primary", id: "exportbtn", onclick: async (e: Event) => {
        const b = e.target as HTMLButtonElement;
        b.disabled = true;
        toast("exporting (a few seconds, longer on a fine grid)…", "info", 4000);
        try {
          const r = await call<any>("export", { ...(resSel.value ? { resolution: Number(resSel.value) } : {}) });
          toast(`exported ${r.files.length} files to ${r.exported_to} (${r.seconds} s)`, "info", 12000);
        } catch (err) {
          toast(err instanceof ApiError ? err.message : String(err), "error", 12000);
        }
        b.disabled = false;
      } }, "Export"),
      h("button", { id: "paritybtn", title: "compare the editing grid with a finer one: peak 2%, land 1%, median 5 m", onclick: async (e: Event) => {
        const b = e.target as HTMLButtonElement;
        b.disabled = true;
        toast("checking parity (finishes the island twice)…", "info", 4000);
        try {
          const r = await call<any>("check", { kinds: ["parity"], args: { parity: { export_resolution: resSel.value ? Number(resSel.value) : 2017 } } });
          toast(`parity ${r.pass ? "PASS" : "FAIL"}: peak ${r.peak_percent}% (≤2), land ${r.land_percent}% (≤1), median ${r.median_dh_m} m (≤5)`, r.pass ? "info" : "error", 14000);
        } catch (err) {
          toast(err instanceof ApiError ? err.message : String(err), "error", 12000);
        }
        b.disabled = false;
      } }, "Parity check"),
    ),
  );
}

function layerPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const S_ = S.schema!;
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const setWater = (patch: Record<string, unknown>) => { const { outlet, ...rest } = (l.water ?? {}) as Record<string, any>; return upd({ water: { ...rest, ...(patch.level === "outlet" || (patch.level === undefined && rest.level === "outlet") ? { outlet } : {}), ...patch } }); };
  const wrap = h("div", {});
  const isZone = l.type === "zone";
  const lower = S.project!.layers.slice(0, S.project!.layers.findIndex((x) => x.id === l.id));

  wrap.append(
    section(`${l.type === "island" ? "Island" : "Zone"}`,
      h("div", { class: "ltitle" }, h("span", { class: "swatch", style: { background: colourOf(l.id) } }), textField("name", l.name, (v) => v.trim() && upd({ name: v.trim() }))),
      row("visible", checkField("visible", l.visible, (v) => upd({ visible: v }))),
      row("locked", checkField("locked", l.locked, (v) => upd({ locked: v }))),
      row("group", textField("group", l.group ?? "", (v) => upd({ group: v.trim() || null }))),
      row("notes", h("textarea", { rows: 2, "data-k": "notes", value: l.notes, onchange: (e: Event) => upd({ notes: (e.target as HTMLTextAreaElement).value }) })),
    ),
  );

  // --- shape
  const sh = l.shape;
  const shapeKids: (Node | null)[] = [];
  if (sh.kind === "derived") {
    const names = (sh.parents ?? []).map((id) => layerById(id)?.name ?? id).join(", ");
    shapeKids.push(
      h("div", { class: "hint" }, `Derived (${sh.op}) from ${names}. It follows its parents.`),
      sh.distance_m !== undefined ? row("distance (m)", numField("derive.d", sh.distance_m, (v) => v !== null && act("derive_shape", { layer: l.id, op: sh.op, parents: sh.parents, distance_m: v }))) : null,
      h("button", { onclick: () => g && act("update_layer", { layer: l.id, changes: { shape_points: g.outline.slice(0, -1), shape_space: "m", shape_kind: "polygon" }, reason: "froze the derived shape to a polygon" }) }, "Freeze to a polygon"),
    );
  } else {
    shapeKids.push(
      row("kind", selField("shape.kind", sh.kind, ["polygon", "spline"], (v) => act("update_layer", { layer: l.id, changes: { shape_points: sh.points ?? [], shape_space: "m", shape_kind: v } }))),
      h("div", { class: "hint" }, `${sh.points?.length ?? 0} points. Drag handles on the map; drag a midpoint to insert; Alt-click a handle to delete.`),
    );
    if (isZone) {
      const parentChoices = ["", ...lower.filter((x) => x.type === "zone" || x.type === "island").map((x) => x.id)];
      shapeKids.push(
        h("details", {},
          h("summary", {}, "Derive from another layer…"),
          row("op", selField("derive.op", "inset", S_.derive_ops.filter((o) => ["inset", "offset"].includes(o)), () => {})),
          row("from", selField("derive.parent", lower.length ? lower[lower.length - 1].id : "", parentChoices.filter(Boolean).map((id) => [id, layerById(id)!.name] as [string, string]), () => {})),
          row("distance (m)", numField("derive.dist", 300, () => {})),
          h("button", {
            onclick: () => {
              const d = wrap.querySelector("details")!;
              const op = (d.querySelector('[data-k="derive.op"]') as HTMLSelectElement).value;
              const parent = (d.querySelector('[data-k="derive.parent"]') as HTMLSelectElement).value;
              const dist = Number((d.querySelector('[data-k="derive.dist"]') as HTMLInputElement).value);
              if (!parent) return toast("pick a layer to derive from", "error");
              act("derive_shape", { layer: l.id, op, parents: [parent], distance_m: dist });
            },
          }, "Derive"),
        ),
      );
    }
  }
  wrap.append(section("Shape", ...shapeKids));

  // --- height, op, tilt (zones) / base height (island)
  if (isZone) {
    const comb = S_.default_combine[l.op] ?? "-";
    wrap.append(
      section("Height",
        row("op", selField("op", l.op, S_.ops, (v) => upd({ op: v })), "extrude raises, inset lowers, set replaces, pull moves the broad shape toward the height by strength and keeps the finer relief (keep detail), flatten smooths toward the parent, mask_only changes nothing (a footprint for other layers)"),
        row("height mode", selField("height_mode", l.height_mode, S_.height_modes, (v) => upd({ height_mode: v })), "relative: above the parent layer's surface; under: below what is there; absolute: metres above sea level"),
        row("height (m)", numField("height_m", l.height_m, (v) => v !== null && upd({ height_m: v }))),
        row("tilt (°)", numField("tilt_deg", l.tilt_deg, (v) => v !== null && upd({ tilt_deg: v }), { min: 0, max: 60 })),
        row("slopes down to (°)", numField("tilt_azimuth_deg", l.tilt_azimuth_deg, (v) => v !== null && upd({ tilt_azimuth_deg: v })), "compass direction the top slopes DOWN toward: 0 north, 90 east"),
        row("clip to island", checkField("clip_to_island", !!l.clip_to_island, (v) => upd({ clip_to_island: v })), "no land is built into the sea, and slopes along the coast run inward. Turn off for something meant to reach past the coast"),
        row("slope sits", selField("edges.anchor", String(l.edges?.anchor ?? "top"), (S_.anchors ?? ["top", "middle", "bottom", "auto"]).map((a) => [a, a === "top" ? "top (slope runs outward)" : a === "bottom" ? "bottom (slope runs inward)" : a === "middle" ? "middle (half each way)" : "auto (inside the higher cell)"] as [string, string]), (v) => act("update_layer", { layer: l.id, changes: { anchor: { anchor: v, edges: "all" } } })), "where the slope sits relative to the outline"),
        row("foot outline", l.foot ? h("span", {}, h("button", { onclick: () => void act("update_layer", { layer: l.id, changes: { set_foot: { clear: true } } }) }, "Remove"), h("button", { title: "turn the foot into an editable polygon", onclick: () => void act("update_layer", { layer: l.id, changes: { set_foot: { derive_distance_m: Math.abs(Number((l.foot as any).distance_m ?? 300)) } } }) }, "Re-derive")) : h("button", { title: "add a second outline around the top: the slope is the band between the two", onclick: () => void act("update_layer", { layer: l.id, changes: { set_foot: { derive_distance_m: 300 } } }) }, "Add (offset 300 m)"), "the top and foot outlines: the slope band between them can vary in width along the edge"),
        l.foot && (l.foot as any).kind === "derived" ? row("foot offset (m)", numField("foot.distance_m", (l.foot as any).distance_m, (v) => v !== null && act("update_layer", { layer: l.id, changes: { set_foot: { derive_distance_m: v } } }))) : null,
        row("lake", checkField("lake", !!l.water, (v) => upd({ water: v ? { kind: "lake", level: "fill" } : null })), "a lake: the zone's footprint holds water (a basin, not a hill)"),
        l.water ? row("lake level", selField("water.level", l.water.level, [["fill", "fill to the lowest ground around it"], ["absolute", "absolute (metres above sea)"], ["outlet", "the water surface of a river node"]], (v) => {
          if (v === "absolute") return setWater({ level: "absolute", level_m: l.water.level_m ?? 0 });
          if (v === "outlet") {
            const net = S.project!.layers.find((x) => x.type === "network" && x.kind !== "path" && (x.nodes ?? []).length);
            if (!net) { toast("there is no river or canyon with nodes to take the level from", "error"); return Promise.resolve(false); }
            return act("update_layer", { layer: l.id, changes: { outlet: { outlet_layer: net.id, outlet_node: net.nodes[net.nodes.length - 1].id } } });
          }
          return setWater({ level: "fill" });
        })) : null,
        l.water && l.water.level === "outlet" ? row("outlet river", selField("water.outlet.layer", String(l.water.outlet?.layer ?? ""), S.project!.layers.filter((x) => x.type === "network" && x.kind !== "path").map((x) => x.name), (v) => { const net = S.project!.layers.find((x) => x.name === v); if (net && net.nodes?.length) void act("update_layer", { layer: l.id, changes: { outlet: { outlet_layer: net.id, outlet_node: net.nodes[net.nodes.length - 1].id } } }); }), "the river or canyon whose node sets the lake's level; it must lie BELOW the lake in the layer list") : null,
        l.water && l.water.level === "outlet" ? row("outlet node", selField("water.outlet.node", String(l.water.outlet?.node ?? ""), ((S.project!.layers.find((x) => x.name === l.water.outlet?.layer)?.nodes ?? []) as { id: string }[]).map((n) => n.id), (v) => act("update_layer", { layer: l.id, changes: { outlet: { outlet_layer: l.water.outlet.layer, outlet_node: v } } })), "the lake stands at this node's water surface") : null,
        l.water && l.water.level === "absolute" ? row("lake level (m)", numField("water.level_m", l.water.level_m, (v) => v !== null && setWater({ level_m: v }))) : null,
        ...(l.water ? lakeRows(l.water, setWater) : []),
        row("parent", selField("parent", l.parent ?? "", [["", "auto (topmost below)"], ...lower.filter((x) => x.type !== "island" || true).map((x) => [x.id, x.name] as [string, string])], (v) => upd({ parent: v || null }))),
        row("combine", selField("combine", l.combine ?? "", [["", `default (${comb})`], ...S_.combines], (v) => upd({ combine: v || null })), "how this layer meets what is below: over (replace), max, min, add"),
        l.op === "flatten" || l.op === "pull" ? row("strength", numField("strength", l.strength, (v) => v !== null && upd({ strength: v }), { min: 0, max: 1, step: 0.05 }), l.op === "pull" ? "0.5 = halfway to the height at the broad scale; 1 with keep detail 0 is the same as set" : undefined) : null,
        l.op === "pull" ? row("keep detail (m)", numField("keep_detail_m", l.keep_detail_m, (v) => v !== null && upd({ keep_detail_m: v }), { min: 0 }), "relief finer than this stays as it is; only the broad shape moves") : null,
        l.op === "flatten" ? row("smooth radius (m)", numField("smooth_radius_m", l.smooth_radius_m, (v) => v !== null && upd({ smooth_radius_m: v }))) : null,
        evalInfo(l),
      ),
    );
  } else {
    wrap.append(section("Height", row("base height (m)", numField("base_height_m", l.base_height_m, (v) => v !== null && upd({ base_height_m: v })), "the island's interior height above sea level"), evalInfo(l)));
  }

  // --- fill
  const fillType = l.fill.type as string;
  const fillFields: (Node | null)[] = [
    row("type", selField("fill.type", fillType, [...Object.keys(S_.fills), ...(S_.fills_later ?? []).map((t) => [`__${t}`, `${t} (later)`] as [string, string])], (v) => !v.startsWith("__") && upd({ fill: { type: v } }))),
    ...valueFields("fill", S_.fills[fillType] ?? {}, l.fill, (patch) => upd({ fill: patch }), ["type"], fillType === "dome" ? { profile: S_.dome_profiles } : {}),
  ];
  if (fillType === "mountain") fillFields.push(h("div", { class: "hint" }, "The range runs along the spine: leave it empty for the long axis of the zone (it is stored on the first edit, so moving a vertex does not slide the peaks). For several crests, a branching range or valleys, use the Ridge tool (G). snowline_m: paints snow above this height."));
  wrap.append(section("Fill", ...fillFields));

  // --- edges / coast
  const cfgKey = isZone ? "edges" : "coast";
  const cfg = l[cfgKey] as { default: Profile; overrides: { edges: number[]; profile: Profile }[]; corner_radius_m: number };
  const coast = !isZone;
  const edgeKids: (Node | null)[] = [
    h("div", { class: "sub" }, isZone ? "Default profile (all edges). The outline is the TOP of the slope; the profile runs outward." : "Default coast profile (the outline is the shoreline)."),
    profilePicker(cfg.default, coast, (p) => act("update_layer", { layer: l.id, changes: { edge_profile: { edges: "all", profile: p } } }), `${l.id}.def`),
    row("corner radius (m)", numField(`${cfgKey}.corner`, cfg.corner_radius_m, (v) => v !== null && act("update_layer", { layer: l.id, changes: { edge_profile: { edges: "all", profile: { ...cfg.default }, corner_radius_m: v } } })), "blends neighbouring edges that have different profiles so there is no seam at the corner"),
  ];
  if (g && g.n_edges > 0) {
    const sel = S.selectedEdges;
    edgeKids.push(h("div", { class: "sub" }, sel.length ? `Selected edges: ${sel.map((e) => "e" + e).join(", ")}` : "Click an edge on the map to give it its own profile (Shift-click extends a range)."));
    if (sel.length) {
      const current = cfg.overrides.find((o) => o.edges.includes(sel[0]))?.profile ?? cfg.default;
      edgeKids.push(
        profilePicker(current, coast, (p) => act("update_layer", { layer: l.id, changes: { edge_profile: { edges: sel, profile: p } } }), `${l.id}.sel`),
        h("button", { onclick: () => act("update_layer", { layer: l.id, changes: { edge_profile: { edges: sel, profile: "default" } } }) }, "Reset selected to the default"),
      );
    }
  }
  if (cfg.overrides.length) {
    edgeKids.push(
      h("div", { class: "sub" }, "Edges with their own profile"),
      ...cfg.overrides.map((o) =>
        h("div", { class: "ovr", onclick: () => { S.selectedEdges = [...o.edges]; changed("selection"); } }, `${o.edges.map((e) => "e" + e).join(", ")}: ${o.profile.type}${o.profile.width_m ? ` ${o.profile.width_m} m` : ""}`),
      ),
    );
  }
  wrap.append(section(isZone ? "Edges" : "Coast", ...edgeKids));

  if (isZone) {
    const ramp = l.ramp as { edges: number[]; length_m: number } | null;
    wrap.append(
      section("Ramp",
        h("div", { class: "hint" }, "A ramp lets a plateau's top rise gradually from the chosen edges, instead of starting at full height."),
        row("ramp edges", textField("ramp.edges", ramp ? ramp.edges.join(",") : "", (v) => {
          const t = v.trim();
          if (!t) return upd({ ramp: null });
          const edges = t.split(",").map((s) => Number(s.trim())).filter((n) => Number.isInteger(n) && n >= 0);
          upd({ ramp: { edges, length_m: ramp?.length_m ?? 400 } });
        }), "edge numbers, comma separated; empty = no ramp"),
        ramp ? row("ramp length (m)", numField("ramp.len", ramp.length_m, (v) => v !== null && upd({ ramp: { edges: ramp.edges, length_m: v } }))) : null,
      ),
    );
  }
  const vs = vertexSection(l, g);
  if (vs) wrap.append(vs);
  return wrap;
}

export function evalInfo(l: Layer): HTMLElement {
  const el = h("div", { class: "evalinfo hint", "data-eval": l.id }, "");
  if (evalCache && evalCache.id === l.id && evalCache.version === S.version) fillEval(el, evalCache.info);
  else
    call<any>("get_layer", { layer: l.id })
      .then((r) => {
        evalCache = { id: l.id, version: S.version, info: r.evaluated };
        const t = root().querySelector(`[data-eval="${l.id}"]`) as HTMLElement | null;
        if (t) fillEval(t, r.evaluated);
      })
      .catch(() => undefined);
  return el;
}

function fillEval(el: HTMLElement, info: any): void {
  if (!info) return;
  const bits: string[] = [];
  if (info.parent) bits.push(`parent: ${info.parent}`);
  if (info.rule) bits.push(`rule: ${info.rule}`);
  if (info.area_km2 !== undefined) bits.push(`${info.area_km2} km²`);
  if (info.min_above_parent_m !== undefined) bits.push(`lowest point ${info.min_above_parent_m} m above the parent`);
  if (info.seconds !== undefined) bits.push(`${info.seconds} s`);
  if (info.problem) bits.push(`problem: ${info.problem}`);
  el.textContent = `Evaluated: ${bits.join(" · ")}`;
}

function render(): void {
  const el = root();
  const active = document.activeElement as HTMLElement | null;
  const focusKey = active && root().contains(active) ? active.getAttribute("data-k") : null;
  const caret = active instanceof HTMLInputElement && active.type === "text" ? active.selectionStart : null;
  clear(el);
  if (!S.project || !S.schema) return;
  const l = layerById(S.selected);
  el.append(h("div", { class: "ptitle" }, l ? "Properties" : "Project"));
  const g = l ? S.geometry.find((x) => x.id === l.id) : undefined;
  el.append(!l ? worldPanel() : l.type === "hill" ? hillPanel(l) : l.type === "network" ? networkPanel(l, g) : l.type === "paint" ? paintPanel(l, g) : l.type === "markup" ? markupLayerPanel(l) : l.type === "partition" ? partitionPanel(l, g) : l.type === "ridge" ? ridgePanel(l, g) : l.type === "line" ? linePanel(l) : l.type === "spots" ? spotsPanel(l) : l.type === "shore" ? shorePanel(l) : l.type === "mesh" ? meshPanel(l) : l.type === "deck" ? deckPanel(l, g) : l.type === "dunes" ? dunesPanel(l, g) : l.type === "relief" ? reliefPanel(l) : l.type === "base" ? basePanel(l) : l.type === "land" ? landPanel(l) : l.type === "reference" ? referencePanel(l, commonSection(l, "Reference layer", (c) => act("update_layer", { layer: l.id, changes: c }))) : layerPanel(l, g));
  if (l && ["island", "zone", "hill", "network"].includes(l.type)) el.append(profileSection(l));
  if (focusKey) {
    const t = el.querySelector(`[data-k="${CSS.escape(focusKey)}"]`) as HTMLInputElement | null;
    if (t) {
      t.focus();
      if (caret !== null && t.setSelectionRange) t.setSelectionRange(caret, caret);
    }
  }
}

export function initProps(): void {
  onChange((what) => {
    if (what.has("project") || what.has("selection") || what.has("geometry")) render();
  });
}
