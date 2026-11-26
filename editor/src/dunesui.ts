/** The Dunes layer's properties panel (v6.1,): the sand body, the size gradient, the crest network (generate / regenerate, the selected crest node's numbers), a profile strip along a crest, the wind dial. */
import { call } from "./api";
import { h, toast } from "./dom";
import { act, checkField, commonSection, numField, row, section, selField } from "./props";
import { S, changed } from "./store";
import type { Geometry, Layer } from "./types";

const SVG = "http://www.w3.org/2000/svg";
const svg = (tag: string, attrs: Record<string, string | number>): SVGElement => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
};

/** A compass dial: drag (or click) to set the bearing the wind comes FROM; the arrow shows where it blows TO. `toward` is shown while the wind is onshore. */
function windDial(l: Layer, toward: number | null, onSet: (bearing: number) => void): HTMLElement {
  const onshore = l.wind_from === "onshore";
  const from = onshore ? ((toward ?? 90) + 180) % 360 : Number(l.wind_from);
  const R = 38;
  const el = svg("svg", { width: 90, height: 90, viewBox: "-45 -45 90 90", class: onshore ? "dial dim" : "dial" }) as SVGSVGElement;
  el.append(svg("circle", { r: R, fill: "rgba(255,255,255,0.04)", stroke: "rgba(255,255,255,0.35)", "stroke-width": 1 }));
  for (const [t, a] of [["N", 0], ["E", 90], ["S", 180], ["W", 270]] as [string, number][]) {
    const tx = svg("text", { x: Math.sin((a * Math.PI) / 180) * (R - 8), y: -Math.cos((a * Math.PI) / 180) * (R - 8) + 3, "text-anchor": "middle", "font-size": 9, fill: "rgba(255,255,255,0.6)" });
    tx.textContent = t;
    el.append(tx);
  }
  // the arrow flies from the bearing the wind comes from, through the middle, to the opposite side
  const a0 = (from * Math.PI) / 180;
  const x0 = Math.sin(a0) * (R - 14), y0 = -Math.cos(a0) * (R - 14);
  el.append(svg("line", { x1: x0, y1: y0, x2: -x0, y2: -y0, stroke: "#ffd23f", "stroke-width": 3, "stroke-linecap": "round" }));
  const hx = -Math.sin(a0) * (R - 14), hy = Math.cos(a0) * (R - 14);
  const ang = ((from + 180) % 360) * (Math.PI / 180);
  const px = (r: number, a: number) => `${hx + Math.sin(a) * r},${hy - Math.cos(a) * r}`;
  el.append(svg("polygon", { points: `${px(0, ang)} ${px(-9, ang - 0.45)} ${px(-9, ang + 0.45)}`, fill: "#ffd23f" }));
  const set = (e: PointerEvent) => {
    const r = el.getBoundingClientRect();
    const dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
    onSet(Math.round(((Math.atan2(dx, -dy) * 180) / Math.PI + 360) % 360));
  };
  el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); set(e as PointerEvent); });
  return el as unknown as HTMLElement;
}

/** A small editor for the size curve: distance fraction (0 to 1, across) against size s (0 to 1, up). Drag a point; click empty space to add one; double-click a point to remove it. */
function curveEditor(l: Layer, commit: (pts: number[][]) => void): HTMLElement {
  const W = 168, H = 84;
  const cv = h("canvas", { width: W, height: H, class: "curvecv", title: "size s against distance from where the dunes start: drag a point, click to add one, double-click a point to remove it" }) as HTMLCanvasElement;
  let pts: number[][] = (l.grow_curve as number[][]).map((p) => [p[0], p[1]]);
  const toPx = (p: number[]) => [4 + p[0] * (W - 8), H - 4 - p[1] * (H - 8)];
  const draw = () => {
    const c = cv.getContext("2d")!;
    c.clearRect(0, 0, W, H);
    c.strokeStyle = "rgba(255,255,255,0.18)";
    c.strokeRect(4, 4, W - 8, H - 8);
    c.strokeStyle = "#ffd23f";
    c.lineWidth = 2;
    c.beginPath();
    pts.forEach((p, i) => { const [x, y] = toPx(p); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();
    c.fillStyle = "#fff";
    for (const p of pts) { const [x, y] = toPx(p); c.beginPath(); c.arc(x, y, 3.5, 0, 6.3); c.fill(); }
  };
  const pos = (e: MouseEvent) => {
    const r = cv.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left - 4) / (W - 8), 0), 1), Math.min(Math.max(1 - (e.clientY - r.top - 4) / (H - 8), 0), 1)];
  };
  const near = (e: MouseEvent) => {
    const r = cv.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    return pts.findIndex((p) => { const [x, y] = toPx(p); return Math.hypot(x - mx, y - my) < 8; });
  };
  let drag = -1;
  cv.addEventListener("pointerdown", (e) => {
    const i = near(e);
    if (i >= 0) drag = i;
    else {
      const [x, y] = pos(e);
      pts.push([x, y]);
      pts.sort((a, b) => a[0] - b[0]);
      drag = pts.findIndex((p) => p[0] === x && p[1] === y);
    }
    cv.setPointerCapture(e.pointerId);
    draw();
  });
  cv.addEventListener("pointermove", (e) => {
    if (drag < 0) return;
    const [x, y] = pos(e);
    const first = drag === 0, last = drag === pts.length - 1;
    pts[drag] = [first ? 0 : last ? 1 : Math.min(Math.max(x, pts[drag - 1][0] + 0.005), pts[drag + 1][0] - 0.005), y];
    draw();
  });
  cv.addEventListener("pointerup", () => { if (drag >= 0) { drag = -1; commit(pts.map((p) => [Math.round(p[0] * 1000) / 1000, Math.round(p[1] * 1000) / 1000])); } });
  cv.addEventListener("dblclick", (e) => {
    const i = near(e);
    if (i > 0 && i < pts.length - 1) { pts.splice(i, 1); draw(); commit(pts); }
  });
  draw();
  return cv;
}

/** The crest's height above the sand and the surfaces under it, along the crest through the selected node (or the first crest): ground (filled), sand surface (line), crest elevation (dashed), the layer's result (solid). */
function profileStrip(l: Layer): HTMLElement {
  const canvas = h("canvas", { width: 270, height: 120, "data-k": "crestprofile" }) as HTMLCanvasElement;
  const note = h("div", { class: "hint" }, "");
  type Ch = { nodes: string[]; distance_m: number[]; crest_m: number[]; sand_surface_m: number[]; ground_m: number[]; after_m: number[]; height_above_sand_m: number[] };
  call<{ crests: Ch[] }>("sample", { at: "crest_profile", args: { layer: l.id, ...(S.selectedNode ? { crest: S.selectedNode } : {}) } })
    .then((r) => {
      const c = r.crests[0];
      const g = canvas.getContext("2d")!;
      const W = canvas.width, H = canvas.height;
      g.fillStyle = "#15181d";
      g.fillRect(0, 0, W, H);
      if (!c) { note.textContent = "No crest to show yet: trace one with the Dune crest tool (Shift+K) or press Generate crests."; return; }
      const all = [...c.crest_m, ...c.sand_surface_m, ...c.ground_m, ...c.after_m];
      const lo = Math.min(0, ...all), hi = Math.max(...all, lo + 1);
      const pad = 6, total = c.distance_m[c.distance_m.length - 1] || 1;
      const X = (d: number) => pad + (d / total) * (W - 2 * pad);
      const Y = (v: number) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
      g.strokeStyle = "#3b6ea8";
      g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(pad, Y(0)); g.lineTo(W - pad, Y(0)); g.stroke();
      g.setLineDash([]);
      g.fillStyle = "rgba(120,130,140,0.45)";
      g.beginPath(); g.moveTo(X(0), Y(lo));
      c.distance_m.forEach((d, i) => g.lineTo(X(d), Y(c.ground_m[i])));
      g.lineTo(X(total), Y(lo)); g.fill();
      const line = (arr: number[], col: string, dash: number[], w: number) => {
        g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash);
        g.beginPath(); c.distance_m.forEach((d, i) => (i ? g.lineTo(X(d), Y(arr[i])) : g.moveTo(X(d), Y(arr[i])))); g.stroke(); g.setLineDash([]);
      };
      line(c.sand_surface_m, "#b89a52", [], 1.2);
      line(c.after_m, "#ffcf4a", [], 1.6);
      line(c.crest_m, "#f2e6d0", [5, 3], 1.2);
      const hs = c.height_above_sand_m;
      note.textContent = `Along the crest through ${c.nodes[0]}…${c.nodes[c.nodes.length - 1]} (${Math.round(total)} m): height above the sand ${Math.round(Math.min(...hs))}–${Math.round(Math.max(...hs))} m. Ground (grey), sand surface (tan), crest elevation (dashed), result (gold).`;
    })
    .catch(() => undefined);
  return h("div", {}, canvas, note);
}

export function dunesPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const gen = (l.generator ?? {}) as Record<string, any>;
  const updGen = (k: string, v: unknown) => upd({ generator: { ...gen, [k]: v } }, "changed a dune generator setting");
  const nodes = (l.nodes ?? []) as { id: string; x: number; y: number; height_m?: number; windward_deg?: number; slip_deg?: number; brink_m?: number; absolute_m?: number; generated?: boolean }[];
  const nGen = nodes.filter((n) => n.generated).length;
  const wrap = h("div", {});
  wrap.append(commonSection(l, "Dunes", upd));
  const nPts = l.shape?.points?.length ?? 0;
  const info = h("div", { class: "evalinfo hint", "data-dune": l.id }, "");
  call<any>("get_layer", { layer: l.id, detail: "stats" })
    .then((r) => {
      const t = document.querySelector(`[data-dune="${l.id}"]`) as HTMLElement | null;
      if (!t) return;
      if (r.problem) { t.textContent = `Problem: ${r.problem}`; return; }
      const rng = (a: number[] | null | undefined) => (a ? `${a[0]}–${a[1]} m` : null);
      const bits = [
        `${r.crests ?? 0} crests`, r.junctions ? `${r.junctions} junctions` : null,
        r.linked_share != null ? `${Math.round(r.linked_share * 100)}% of crest length linked` : null,
        r.height_near_start_m ? `${rng(r.height_near_start_m)} near the start` : null, r.height_at_full_size_m ? `${rng(r.height_at_full_size_m)} at full size` : null,
        r.sand_depth_max_m != null ? `sand ${r.sand_depth_min_m}–${r.sand_depth_max_m} m` : null,
        r.steepest_slope_deg != null ? `steepest ${r.steepest_slope_deg}°` : null, r.steepest_sand_slope_deg != null ? `steepest sand ${r.steepest_sand_slope_deg}° at ${r.steepest_at?.map((v: number) => Math.round(v)).join(", ")}` : null,
        r.ramped_share ? `${Math.round(r.ramped_share * 100)}% of crest length ramped` : null, r.centred_held_cells ? `centring held back at ${r.centred_held_cells} cells near ${r.centred_held_at?.map((v: number) => Math.round(v)).join(", ")} (kept above the sea)` : null, r.area_km2 != null ? `${r.area_km2} km²` : null,
      ];
      const w = (r.warnings ?? []).length;
      t.textContent = `Built: ${bits.filter(Boolean).join(" · ")}${r.note ? `. ${r.note}` : ""}${r.migrated ? `. ${r.migrated}` : ""}${w ? `. ${w} crest(s) taller than ${Math.round(l.max_height_ratio * 100)}% of their spacing (see Warnings)` : ""}`;
    })
    .catch(() => undefined);
  const generate = async (keep: boolean, mode: "replace" | "gaps" = "replace") => {
    try {
      const r = await call<any>("generate", { kind: "dune_crests", layer: l.id, args: { keep_edited: keep, mode }, reason: mode === "gaps" ? "filled the gaps between dune crests" : keep ? "regenerated dune crests (kept my edits)" : "generated dune crests" });
      const rep = r.generated ?? {};
      toast(`${rep.crests ?? 0} crests, ${rep.junctions ?? 0} junctions${r.kept_nodes ? `, kept ${r.kept_nodes} of your nodes` : ""}`, "info");
    } catch (e) {
      toast(String((e as Error).message ?? e), "error", 9000);
    }
  };
  wrap.append(
    section("Footprint",
      h("div", { class: "hint" }, `${nPts >= 3 ? `polygon of ${nPts} points` : "no polygon yet: draw one with the Dunes tool (Shift+D)"}. The field is clipped to the island.`),
      row("clip to island", checkField("clip_to_island", !!l.clip_to_island, (v) => upd({ clip_to_island: v }))),
      row("edge fade (m)", numField("edge_fade_m", l.edge_fade_m, (v) => v !== null && upd({ edge_fade_m: v }), { min: 0 }), "the sand depth falls to zero over this distance at the footprint's edge (never less than 60 m is used)"),
      info,
    ),
    section("Crests",
      h("div", { class: "hint" }, `${nodes.length ? `${nodes.length} nodes (${nGen} generated, ${nodes.length - nGen} yours)` : "no crests yet"}. Trace a crest with the Dune crest tool (Shift+K); start on a node to fork. Drag a node, click a link's dot to add one, Alt-click a node to delete it. Editing a crest makes it yours: Regenerate leaves it alone.`),
      h("div", { class: "btnrow" },
        h("button", { class: "primary", title: "fill the footprint with a crest network (replaces the crests that were generated; keeps the ones you traced or edited)", onclick: () => void generate(true) }, nodes.length ? "Regenerate (keep my edits)" : "Generate crests"),
        nodes.length ? h("button", { title: "add crests only where there are none; no crest is changed", onclick: () => void generate(true, "gaps") }, "Fill gaps only") : null,
        nodes.length ? h("button", { title: "replace EVERY crest, including the ones you edited", onclick: () => void generate(false) }, "Replace all") : null,
      ),
      row("back slope (°)", numField("windward_deg", l.windward_deg, (v) => v !== null && upd({ windward_deg: v }), { min: 2, max: 30 }), "the gentle windward back (crests along the wind get two steep sides)"),
      row("slip face (°)", numField("slip_deg", l.slip_deg, (v) => v !== null && upd({ slip_deg: v }), { min: 15, max: 45 }), "the angle of repose: no slope in the field is steeper than this (within a degree)"),
      row("brink (m)", numField("brink_m", l.brink_m, (v) => v !== null && upd({ brink_m: v }), { min: 0.5 }), "the rounded brink at the top of a slip face"),
      row("max height / spacing", numField("max_height_ratio", l.max_height_ratio, (v) => v !== null && upd({ max_height_ratio: v }), { min: 0.02, max: 1, step: 0.01 }), "a crest taller than this fraction of the distance to its neighbour draws a warning"),
      row("bowl smoothing (m)", numField("smooth_m", l.smooth_m, (v) => v !== null && upd({ smooth_m: v }), { min: 0 }), "bowl floors and windward backs are smoothed over this; brinks and slip faces stay sharp"),
    ),
    section("Generator",
      h("div", { class: "hint" }, "Used by Generate / Regenerate: crest lines of a phase field, broken into crescents where the sand is thin, joined into Y-junction networks where it is plentiful."),
      row("spacing at start (m)", numField("g.s0", gen.spacing_start_m, (v) => v !== null && updGen("spacing_start_m", v), { min: 20 })),
      row("spacing at full size (m)", numField("g.s1", gen.spacing_full_m, (v) => v !== null && updGen("spacing_full_m", v), { min: 20 })),
      row("sinuosity", numField("g.sin", gen.sinuosity, (v) => v !== null && updGen("sinuosity", v), { min: 0, max: 1, step: 0.05 }), "how far the crests wander, as a fraction of their spacing"),
      row("horn", numField("g.horn", gen.horn, (v) => v !== null && updGen("horn", v), { min: 0, max: 1, step: 0.05 }), "short isolated crests bend their ends downwind into horns"),
      row("link reach", numField("g.link", gen.link_ratio, (v) => v !== null && updGen("link_ratio", v), { min: 0, max: 2, step: 0.05 }), "how far a crest end looks for another crest to join (also scaled by the sand supply)"),
      row("foredune", checkField("g.fore", !!gen.foredune, (v) => updGen("foredune", v)), "one long taller crest parallel to the shore (when the dunes grow from the shore)"),
      row("foredune inland (m)", numField("g.foreM", gen.foredune_m, (v) => v !== null && updGen("foredune_m", v), { min: 0 })),
      row("longest crest (m)", numField("g.maxlen", gen.max_crest_length_m, (v) => v !== null && updGen("max_crest_length_m", v), { min: 0 }), "a longer crest is split into pieces with a gap between them (0 = no limit)"),
      row("variety", numField("g.variety", gen.variety, (v) => v !== null && updGen("variety", v), { min: 0, max: 1, step: 0.05 }), "0 = the crests as traced; more mixes in crescents, short sinuous crests and pieces set off to the side"),
      row("seed", numField("g.seed", gen.seed_offset, (v) => v !== null && updGen("seed_offset", Math.round(v)), { min: 0, step: 1 }), "a different number gives a different, equally valid network"),
    ),
  );
  const selNode = nodes.find((n) => n.id === S.selectedNode);
  if (selNode) {
    const set = (props: Record<string, unknown>) => act("update_item", { layer: l.id, path: `nodes[${selNode.id}]`, value: props });
    const clearBtn = (k: string) => h("button", { class: "mini", title: "use the layer's / the gradient's value", onclick: () => void set({ clear: [k] }) }, "↺");
    wrap.append(section(`Crest node ${selNode.id}${selNode.generated ? " (generated)" : ""}`,
      row("height above sand (m)", h("span", { class: "btnrow" }, numField("dn.h", selNode.height_m ?? null, (v) => v !== null && set({ height_m: v }), { min: 0.5, nullable: true, placeholder: "gradient" }), clearBtn("height_m")), "empty: the size-gradient height"),
      row("pin elevation (m)", h("span", { class: "btnrow" }, numField("dn.a", selNode.absolute_m ?? null, (v) => v !== null && set({ absolute_m: v }), { nullable: true, placeholder: "off" }), clearBtn("absolute_m")), "pin the crest to this height above sea level instead"),
      row("back slope (°)", h("span", { class: "btnrow" }, numField("dn.w", selNode.windward_deg ?? null, (v) => v !== null && set({ windward_deg: v }), { min: 2, max: 30, nullable: true, placeholder: String(l.windward_deg) }), clearBtn("windward_deg"))),
      row("slip face (°)", h("span", { class: "btnrow" }, numField("dn.s", selNode.slip_deg ?? null, (v) => v !== null && set({ slip_deg: v }), { min: 15, max: 45, nullable: true, placeholder: String(l.slip_deg) }), clearBtn("slip_deg"))),
      row("brink (m)", h("span", { class: "btnrow" }, numField("dn.b", selNode.brink_m ?? null, (v) => v !== null && set({ brink_m: v }), { min: 0.5, nullable: true, placeholder: String(l.brink_m) }), clearBtn("brink_m"))),
      h("div", { class: "btnrow" },
        h("button", { onclick: () => { S.selectedNode = null; changed("selection"); } }, "Deselect"),
        h("button", { title: "delete this node (its neighbours are joined)", onclick: () => void act("remove_item", { layer: l.id, path: `nodes[${selNode.id}]`, bridge: true }) }, "Delete node"),
      ),
    ));
  }
  if (nodes.length) wrap.append(section("Profile", profileStrip(l)));
  wrap.append(
    section("Wind",
      h("div", { class: "winddial" },
        windDial(l, g?.wind?.toward_deg ?? null, (b) => void upd({ wind_from: b }, "set the dune wind")),
        h("div", { class: "winddial-side" },
          h("button", { class: l.wind_from === "onshore" ? "on" : "", title: "the wind blows from the sea inward, following the nearest stretch of coast", onclick: () => void upd({ wind_from: "onshore" }, "dune wind: onshore") }, "Onshore"),
          row("from (°)", numField("wind_from", l.wind_from === "onshore" ? null : Number(l.wind_from), (v) => v !== null && upd({ wind_from: ((v % 360) + 360) % 360 }), { nullable: false, placeholder: "onshore", step: 1 }), "the compass bearing the wind comes FROM; the steep slip face looks away from it"),
        ),
      ),
      row("coast smoothing (m)", numField("wind_smooth_m", l.wind_smooth_m, (v) => v !== null && upd({ wind_smooth_m: v }), { min: 10 }), "onshore: the coast's direction is averaged over this, so a small headland does not swing the dunes around"),
    ),
    section("Sand body",
      h("div", { class: "hint" }, "One continuous sand body under the crests: it deepens with the size gradient, stays off ground that stands well above its surroundings, thins in the lee of high ground, and drapes over the land."),
      row("sand supply", h("input", { type: "range", "data-k": "supply", min: "0", max: "1", step: "0.05", value: String(l.supply), onchange: (e: Event) => void upd({ supply: Number((e.target as HTMLInputElement).value) }) }), "scales the sand depth; also how readily the generator joins crests"),
      row("depth at start (m)", numField("depth_start_m", l.depth_start_m, (v) => v !== null && upd({ depth_start_m: v }), { min: 0 })),
      row("depth at full size (m)", numField("depth_full_m", l.depth_full_m, (v) => v !== null && upd({ depth_full_m: v }), { min: 0 })),
      row("bare above (m)", numField("thin_over_m", l.thin_over_m, (v) => v !== null && upd({ thin_over_m: v }), { min: 1 }), "ground standing this far above its surroundings stays bare: rock and hills poke through"),
      row("surroundings radius (m)", numField("thin_radius_m", l.thin_radius_m, (v) => v !== null && upd({ thin_radius_m: v }), { min: 50 }), "the surroundings are the ground averaged over this radius, with the sea floor counted as sea level, so a coastal slope is not high ground"),
      row("drape (m)", numField("drape_m", l.drape_m, (v) => v !== null && upd({ drape_m: v }), { min: 0 }), "the sand surface is the ground plus sand smoothed over this, so it follows the land without copying its small bumps"),
      row("shelter keeps", numField("shelter_factor", l.shelter_factor, (v) => v !== null && upd({ shelter_factor: v }), { min: 0, max: 1, step: 0.05 }), "the fraction of the sand depth kept in the lee of high ground (1 = no effect)"),
      row("pile distance (m)", numField("pile_distance_m", l.pile_distance_m, (v) => v !== null && upd({ pile_distance_m: v }), { min: 0 }), "sand ramps up against steep ground this far downwind (0 = off)"),
      row("pile fraction", numField("pile_fraction", l.pile_fraction, (v) => v !== null && upd({ pile_fraction: v }), { min: 0, max: 1, step: 0.05 }), "... to at most this fraction of the obstacle's rise"),
    ),
    section("Datum and slopes",
      row("datum", selField("datum", String(l.datum ?? "ground"), [["ground", "ground (the dunes only add)"], ["centred", "centred (rise above and fall below the ground)"]], (v) => upd({ datum: v })), "centred takes the field's local mean out, so the land under a big field is not raised"),
      l.datum === "centred" ? row("centre strength", numField("centre_strength", l.centre_strength, (v) => v !== null && upd({ centre_strength: v }), { min: 0, max: 1, step: 0.05 }), "how much of the mean is taken out") : null,
      row("up-slope ramps", numField("upslope_ramp", l.upslope_ramp, (v) => v !== null && upd({ upslope_ramp: v }), { min: 0, max: 1, step: 0.05 }), "where a crest runs up rising ground it becomes a low rounded ramp of sand (0 = off)"),
      row("full ramp at (°)", numField("ramp_slope_deg", l.ramp_slope_deg, (v) => v !== null && upd({ ramp_slope_deg: v }), { min: 2, max: 60 }), "a ground rise this steep downwind gives the full ramp"),
      h("div", { class: "btnrow" }, h("button", { title: "stores the opposite of this field's local mean in a Base layer below it (add one first: layer type Base)", onclick: () => void call("generate", { kind: "compensate", layer: l.id, args: {}, reason: "compensated the dune field in the Base layer" }).then(() => toast("compensated in the Base layer", "info")).catch((e) => toast(String((e as Error).message ?? e), "error", 9000)) }, "Compensate in Base layer")),
    ),
    section("Size gradient",
      row("grows from", selField("grow_from", String(l.grow_from), [["shore", "the shore"], ["line", "a drawn line"], ["paint", "a paint layer"]], (v) => upd({ grow_from: v })), "crests are smallest and closest where the gradient starts and reach full size over the distance below"),
      l.grow_from === "paint"
        ? row("paint layer", selField("grow_paint", String(l.grow_paint ?? ""), [["", "(choose)"], ...(S.project?.layers ?? []).filter((x) => x.type === "paint").map((x) => [x.id, x.name] as [string, string])], (v) => upd({ grow_paint: v || null })), "a paint layer BELOW this one; its 0 to 1 weight is the size")
        : row("full size after (m)", numField("grow_distance_m", l.grow_distance_m, (v) => v !== null && upd({ grow_distance_m: v }), { min: 1 })),
      l.grow_from === "line" ? h("div", { class: "hint" }, `${(l.grow_line?.length ?? 0) >= 2 ? `line of ${l.grow_line.length} points` : "no line yet: set grow_line with the agent (a list of points)"}`) : null,
      row("curve", curveEditor(l, (pts) => void upd({ grow_curve: pts }, "edited the dune size curve")), "how the size rises with distance"),
      row("height at start (m)", numField("height0", l.height_m[0], (v) => v !== null && upd({ height_m: [v, l.height_m[1]] }), { min: 0.5 }), "crest height above the sand where the gradient starts (a node's own height overrides it)"),
      row("height at full size (m)", numField("height1", l.height_m[1], (v) => v !== null && upd({ height_m: [l.height_m[0], v] }), { min: 0.5 })),
    ),
    section("Surface and detail",
      row("paint sand", checkField("paint_sand", !!l.paint_sand, (v) => upd({ paint_sand: v }))),
      row("crisp", checkField("crisp", !!l.crisp, (v) => upd({ crisp: v })), "protect the dunes from detail noise and droplet erosion (erosion would trench them)"),
      row("noise scale", numField("noise_scale", l.noise_scale, (v) => v !== null && upd({ noise_scale: v }), { min: 0, step: 0.1 })),
      row("erosion scale", numField("erosion_scale", l.erosion_scale, (v) => v !== null && upd({ erosion_scale: v }), { min: 0, step: 0.1 })),
    ),
  );
  return wrap;
}
