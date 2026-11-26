/** v5 W2 editor pieces: the ridge, spot-heights, shore and guide-mesh panels, and the helpers the map uses for ridge handles.
 *  Kept in one file so props.ts and map.ts only gain a call each. */
import { call } from "./api";
import { h, modal } from "./dom";
import { S, changed } from "./store";
import type { Geometry, Layer, XY } from "./types";
import { act, checkField, commonSection, gullyRows, numField, row, section, selField } from "./props";
import { traceSection } from "./reliefui";

const FLANKS = ["knife", "rounded", "convex", "concave"];

// ----------------------------------------------------------------------------- ridge geometry for the map

export interface RidgeNode {
  id: string;
  x: number;
  y: number;
  elevation_m?: number;
  bx?: number;
  by?: number;
  width_m?: number;
  [k: string]: any;
}

/** The unit direction along the crest at a node (toward a neighbour, or away from one at an end). */
export function crestDir(nodes: RidgeNode[], links: [string, string][], id: string): XY {
  const me = nodes.find((n) => n.id === id)!;
  const nb = links.filter((l) => l.includes(id)).map((l) => nodes.find((n) => n.id === (l[0] === id ? l[1] : l[0]))!).filter(Boolean);
  let dx = 0;
  let dy = 0;
  if (nb.length >= 2) {
    dx = nb[1].x - nb[0].x;
    dy = nb[1].y - nb[0].y;
  } else if (nb.length === 1) {
    dx = nb[0].x - me.x;
    dy = nb[0].y - me.y;
  }
  const l = Math.hypot(dx, dy) || 1;
  return [dx / l, dy / l];
}

/** Where the foot centre, and the end of its width ring, lie for a node. */
export function footPoints(g: Geometry, n: RidgeNode): { centre: XY; ring: XY } {
  const nodes = (g.nodes ?? []) as RidgeNode[];
  const links = (g.links ?? []) as [string, string][];
  const w = n.width_m ?? (g as any).defaults?.width_m ?? 900;
  const c: XY = [n.bx ?? n.x, n.by ?? n.y];
  const d = crestDir(nodes, links, n.id);
  const nrm: XY = [-d[1], d[0]];
  return { centre: c, ring: [c[0] + (nrm[0] * w) / 2, c[1] + (nrm[1] * w) / 2] };
}

// ----------------------------------------------------------------------------- ridge panel

export function ridgePanel(l: Layer, g: Geometry | undefined): HTMLElement {
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const nodes = (l.nodes ?? []) as RidgeNode[];
  const links = (l.links ?? []) as [string, string][];
  const df = l.defaults as { width_m: number; flank: string; sharpness: number; elevation_m: number };
  const wrap = h("div", {});
  wrap.append(commonSection(l, "Ridge", upd));
  wrap.append(
    section("Shape",
      h("div", { class: "hint" }, "Draw with the Ridge tool (G): click the tops, double-click to end. Start a line on an existing node to fork from it. Each node has a top (diamond: position and elevation) and a foot (circle: centre and width ring). Drag the foot off to one side and the ridge leans: steeper and shorter toward the lean."),
      row("jaggedness", numField("jaggedness", l.jaggedness, (v) => v !== null && upd({ jaggedness: v }), { min: 0, max: 1, step: 0.05 }), "ridged noise along the crest, scaled by the flank height so the foot stays smooth"),
      row("coast fade (m)", numField("coast_fade_m", l.coast_fade_m, (v) => v !== null && upd({ coast_fade_m: v }), { min: 0 }), "a ridge clipped to the island fades out over this distance inland, so it meets the coast without a one-cell wall (0 = cut off at the outline)"),
      row("junction blend (m)", numField("junction_blend_m", l.junction_blend_m, (v) => v !== null && upd({ junction_blend_m: v }), { min: 0 }), "how softly branches meet at a fork"),
      row("default elevation (m)", numField("df.e", df.elevation_m, (v) => v !== null && upd({ defaults: { elevation_m: v } }))),
      row("default width (m)", numField("df.w", df.width_m, (v) => v !== null && upd({ defaults: { width_m: v } }), { min: 1 })),
      row("default flank", selField("df.f", df.flank, FLANKS, (v) => upd({ defaults: { flank: v } }))),
      row("default sharpness", numField("df.s", df.sharpness, (v) => v !== null && upd({ defaults: { sharpness: v } }), { min: 0.2, max: 10, step: 0.1 })),
      ridgeEval(g),
    ),
  );
  wrap.append(
    section("Flank relief",
      h("div", { class: "hint" }, "Spurs and hollows across the flanks: nothing at the crest, strongest mid-flank, fading to nothing at the foot. A ridge saved before this existed keeps smooth flanks until you turn it on."),
      row("flank relief", checkField("flank_relief", !!l.flank_relief, (v) => upd({ flank_relief: v })), "spurs and hollows on the flanks"),
      row("spacing (m)", numField("relief_spacing_m", l.relief_spacing_m, (v) => v !== null && upd({ relief_spacing_m: v }), { min: 20, step: 10 }), "distance between spurs along the crest"),
      row("depth (m)", numField("relief_depth_m", l.relief_depth_m, (v) => v !== null && upd({ relief_depth_m: v }), { min: 0, step: 1 }), "how far a hollow lies below its neighbouring spurs, at the most"),
      row("irregularity", numField("relief_irregularity", l.relief_irregularity, (v) => v !== null && upd({ relief_irregularity: v }), { min: 0, max: 1, step: 0.05 }), "how much spacing and depth vary"),
      row("flank curve", numField("flank_curve", l.flank_curve, (v) => v !== null && upd({ flank_curve: v }), { min: -1, max: 1, step: 0.1 }), "-1 concave … +1 convex, on top of each node's flank shape"),
      ...gullyRows(l, upd),
    ),
  );
  wrap.append(section("Profile", profileStrip(l)));
  const selId = S.selectedNode;
  const sel = nodes.find((n) => n.id === selId);
  const nodeKids: (Node | null)[] = [
    h("div", { class: "btnrow" }, ...nodes.map((n) => h("button", { class: n.id === selId ? "primary" : "", onclick: () => { S.selectedNode = n.id; changed("selection"); } }, n.id))),
  ];
  if (sel) {
    const set = (props: Record<string, unknown>) => act("update_item", { layer: l.id, path: `nodes[${sel.id}]`, value: props });
    const off = Math.hypot((sel.bx ?? sel.x) - sel.x, (sel.by ?? sel.y) - sel.y);
    nodeKids.push(
      row("elevation (m)", numField("rn.e", sel.elevation_m ?? df.elevation_m, (v) => v !== null && set({ elevation_m: v })), "metres above sea level: the crest passes exactly through it"),
      row("width (m)", numField("rn.w", sel.width_m ?? df.width_m, (v) => v !== null && set({ width_m: v }), { min: 1 }), "across the foot"),
      h("div", { class: "hint" }, off > 1 ? `The foot is ${off.toFixed(0)} m off the top: the ridge leans.` : "The foot is under the top."),
      off > 1 ? h("button", { onclick: () => set({ foot_under_top: true }) }, "Foot under top") : null,
      row("left flank", selField("rn.fl", sel.flank_l ?? df.flank, FLANKS, (v) => set({ flank_l: v })), "left of the crest, first node to last"),
      row("left sharpness", numField("rn.sl", sel.sharp_l ?? df.sharpness, (v) => v !== null && set({ sharp_l: v }), { min: 0.2, max: 10, step: 0.1 })),
      row("right flank", selField("rn.fr", sel.flank_r ?? df.flank, FLANKS, (v) => set({ flank_r: v }))),
      row("right sharpness", numField("rn.sr", sel.sharp_r ?? df.sharpness, (v) => v !== null && set({ sharp_r: v }), { min: 0.2, max: 10, step: 0.1 })),
      row("massif (m)", numField("rn.m", sel.massif_m ?? 0, (v) => v !== null && set({ massif_m: v }), { min: 0 }), "raises the ground under the whole foot band by this much"),
      h("button", { class: "danger", onclick: () => { S.selectedNode = null; void act("remove_item", { layer: l.id, path: `nodes[${sel.id}]`, bridge: true }); } }, "Remove node"),
    );
  } else nodeKids.push(h("div", { class: "hint" }, "Click a node on the map (or above) to edit it."));
  wrap.append(section("Nodes", ...nodeKids));

  const spurs = (l.spurs ?? []) as { link: [string, string]; count: number; side: string }[];
  const linkNames = links.map((k) => `${k[0]}-${k[1]}`);
  const spurKids: (Node | null)[] = [h("div", { class: "hint" }, "Automatic spurs along a link: off unless you add them. The same seed gives the same spurs wherever else you edit.")];
  for (const s of spurs) {
    spurKids.push(h("div", { class: "btnrow" }, h("span", {}, `${s.link[0]}-${s.link[1]}: ${s.count} (${s.side})`), h("button", { class: "danger", onclick: () => void act("update_layer", { layer: l.id, changes: { set_spurs: { link: s.link, remove: true } } }) }, "Remove")));
  }
  if (linkNames.length) {
    let pick = linkNames[0];
    let count = 3;
    spurKids.push(
      row("link", selField("sp.l", pick, linkNames, (v) => (pick = v))),
      row("count", numField("sp.c", count, (v) => v !== null && (count = v), { min: 1, max: 40, step: 1 })),
      h("button", { onclick: () => void act("update_layer", { layer: l.id, changes: { set_spurs: { link: pick.split("-"), count } }, reason: "added automatic spurs" }) }, "Add spurs to this link"),
    );
  }
  wrap.append(section("Spurs", ...spurKids));
  return wrap;
}

/** The crest elevation along the ridge (solid) over the ground beneath it (filled), each chain after the other. */
function profileStrip(l: Layer): HTMLElement {
  const canvas = h("canvas", { width: 270, height: 110, "data-k": "ridgeprofile" });
  const note = h("div", { class: "hint" }, "");
  call<{ chains: { nodes: string[]; distance_m: number[]; crest_m: number[]; ground_m: number[]; after_m: number[] }[] }>("sample", { at: "ridge_profile", args: { layer: l.id } })
    .then((r) => {
      const g = canvas.getContext("2d")!;
      const W = canvas.width;
      const H = canvas.height;
      g.fillStyle = "#15181d";
      g.fillRect(0, 0, W, H);
      const chains = r.chains;
      if (!chains.length) return;
      const gap = 14;
      const total = chains.reduce((s, c) => s + c.distance_m[c.distance_m.length - 1], 0) + gap * (chains.length - 1);
      const all = chains.flatMap((c) => [...c.crest_m, ...c.ground_m, ...c.after_m]);
      const lo = Math.min(0, ...all);
      const hi = Math.max(...all, lo + 1);
      const pad = 6;
      const X = (d: number) => pad + (d / total) * (W - 2 * pad);
      const Y = (v: number) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
      g.strokeStyle = "#3b6ea8";
      g.setLineDash([3, 3]);
      g.beginPath();
      g.moveTo(pad, Y(0));
      g.lineTo(W - pad, Y(0));
      g.stroke();
      g.setLineDash([]);
      let x0 = 0;
      for (const c of chains) {
        const xs = c.distance_m.map((d) => x0 + d);
        g.fillStyle = "rgba(120,130,140,0.45)";
        g.beginPath();
        g.moveTo(X(xs[0]), Y(lo));
        xs.forEach((d, i) => g.lineTo(X(d), Y(c.ground_m[i])));
        g.lineTo(X(xs[xs.length - 1]), Y(lo));
        g.fill();
        g.strokeStyle = "#ffcf4a";
        g.lineWidth = 1.5;
        g.beginPath();
        xs.forEach((d, i) => (i ? g.lineTo(X(d), Y(c.after_m[i])) : g.moveTo(X(d), Y(c.after_m[i]))));
        g.stroke();
        g.strokeStyle = "#f2e6d0";
        g.setLineDash([5, 3]);
        g.beginPath();
        xs.forEach((d, i) => (i ? g.lineTo(X(d), Y(c.crest_m[i])) : g.moveTo(X(d), Y(c.crest_m[i]))));
        g.stroke();
        g.setLineDash([]);
        x0 += c.distance_m[c.distance_m.length - 1] + gap;
      }
      g.fillStyle = "#9aa";
      g.font = "10px sans-serif";
      g.fillText(`${lo.toFixed(0)} to ${hi.toFixed(0)} m`, pad, 11);
      note.textContent = "dashed: the elevation the nodes ask for; solid: the height after the ridge; grey: the ground beneath it. Where solid sits below dashed, something later in the list (a keep-out, a zone) lowers it.";
    })
    .catch(() => undefined);
  return h("div", {}, canvas, note);
}

function ridgeEval(g: Geometry | undefined): HTMLElement {
  const info = (g as any)?.problem;
  return h("div", { class: "hint" }, info ? `problem: ${info}` : "");
}

// ----------------------------------------------------------------------------- spot heights

export function spotsPanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const pts = (l.points ?? []) as { id: string; x: number; y: number; height_m: number; radius_m: number; mode: string }[];
  const kids: (Node | null)[] = [h("div", { class: "hint" }, "Place spots with the Spot tool (T), then drag them. A hard spot pulls the ground exactly to its height inside its radius; a soft one moves it halfway. Spots act on what is below them in the layer list.")];
  for (const s of pts) {
    const set = (props: Record<string, unknown>) => act("update_item", { layer: l.id, path: `spots[${s.id}]`, value: props });
    kids.push(
      h("div", { class: `btnrow ${s.id === S.selectedNode ? "sel" : ""}` },
        h("b", {}, s.id),
        numField(`sp.${s.id}.h`, s.height_m, (v) => v !== null && set({ height_m: v }), { step: 1 }),
        numField(`sp.${s.id}.r`, s.radius_m, (v) => v !== null && set({ radius_m: v }), { min: 1 }),
        selField(`sp.${s.id}.m`, s.mode, ["hard", "soft"], (v) => set({ mode: v })),
        h("button", { class: "danger", onclick: () => void act("remove_item", { layer: l.id, path: `spots[${s.id}]` }) }, "×"),
      ),
    );
  }
  if (!pts.length) kids.push(h("div", { class: "hint" }, "No spots yet."));
  kids.push(h("div", { class: "hint" }, "Fields: height (m above sea), radius (m), mode."));
  return h("div", {}, commonSection(l, "Spot heights", upd), section(`Spots (${pts.length})`, ...kids));
}

// ----------------------------------------------------------------------------- shore field

export function shorePanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const segs = (l.segments ?? []) as any[];
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "One field by distance inland from the island's coast, set per stretch of coast. Stretches are fractions of the outline's length (0 to 1 from its first point). Beaches, dunes and cliffs read the same field, so neighbours meet at the same height. It acts on the ground below it."),
    row("reach (m)", numField("reach_m", l.reach_m, (v) => v !== null && upd({ reach_m: v }), { min: 10 }), "how far inland the field acts"),
    row("cross-fade", numField("blend_t", l.blend_t, (v) => v !== null && upd({ blend_t: v }), { min: 0, max: 0.25, step: 0.005 }), "how softly one stretch turns into the next, as a fraction of the outline (0 = abrupt)"),
  ];
  for (const s of segs) {
    const set = (props: Record<string, unknown>) => act("add_item", { layer: l.id, list_name: "segments", item: { from_t: s.from_t, to_t: s.to_t, kind: s.kind, ...props, create: false } });
    const f = (k: string, label: string, min = 0) => row(label, numField(`sh.${s.id}.${k}`, s[k], (v) => v !== null && set({ [k]: v }), { min }));
    kids.push(
      h("div", { class: "pgroup" },
        h("b", {}, `${s.id}: ${s.from_t.toFixed(2)} to ${s.to_t.toFixed(2)}`),
        row("kind", selField(`sh.${s.id}.kind`, s.kind, ["beach", "dunes", "cliff", "none"], (v) => act("add_item", { layer: l.id, list_name: "segments", item: { from_t: s.from_t, to_t: s.to_t, kind: v, create: false } }))),
        s.kind === "beach" || s.kind === "dunes" ? f("beach_width_m", "beach width (m)", 1) : null,
        s.kind === "beach" || s.kind === "dunes" ? f("beach_height_m", "beach height (m)") : null,
        s.kind === "dunes" ? f("dune_width_m", "dune width (m)", 1) : null,
        s.kind === "dunes" ? f("dune_rise_m", "dune rise (m)") : null,
        s.kind === "cliff" ? f("cliff_height_m", "cliff height (m)", 1) : null,
        s.kind === "cliff" ? f("face_deg", "face angle (°)", 5) : null,
      ),
    );
  }
  let from = 0;
  let to = 0.25;
  let kind = "beach";
  kids.push(
    h("div", { class: "pgroup" },
      h("b", {}, "Set a stretch"),
      row("from", numField("sh.new.from", from, (v) => v !== null && (from = v), { min: 0, max: 1, step: 0.01 })),
      row("to", numField("sh.new.to", to, (v) => v !== null && (to = v), { min: 0, max: 1, step: 0.01 }), "from > to wraps past the start of the outline"),
      row("kind", selField("sh.new.kind", kind, ["beach", "dunes", "cliff", "none"], (v) => (kind = v))),
      h("button", { onclick: () => void act("add_item", { layer: l.id, list_name: "segments", item: { from_t: from, to_t: to, kind }, reason: "set a shore stretch" }) }, "Apply"),
    ),
  );
  return h("div", {}, commonSection(l, "Shore field", upd), section("Coast", ...kids));
}

// ----------------------------------------------------------------------------- guide mesh

export function meshPanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const al = (props: Record<string, unknown>) => act("align", { layer: l.id, op: "mesh", args: props });
  const pl = l.place as { scale: number; offset_m: [number, number]; rotation_deg: number; sea_level_m: number; z_scale: number };
  const src = l.source as { path: string; kind: string } | null;
  let islandLen = 0;
  const report = h("div", { class: "hint", "data-k": "mesh-report" }, "");
  const show = async () => {
    try {
      const r = await call<any>("get_layer", { layer: l.id, detail: "stats" });
      report.textContent = r.nudge_to_build_m ? `mesh land centre ${r.mesh_land_centre_m?.map(Math.round)} m, build land centre ${r.build_land_centre_m?.map(Math.round)} m; nudging the mesh by ${r.nudge_to_build_m.map(Math.round)} m would line the centres up. Mesh peak ${r.mesh_peak_m} m.` : r.mesh_has_data ? "the mesh has data but no land above sea level: check sea level and scale" : "the mesh does not reach the map: check offset and scale";
    } catch (e) {
      report.textContent = String((e as any)?.message ?? e);
    }
  };
  return h("div", {},
    commonSection(l, "Guide mesh", upd),
    section("Source",
      h("div", { class: "hint" }, src ? `${src.path} (${src.kind}). A guide only: it is shown and placed, never scored or built from. Use the 3D view's Build / Mesh / Both switch to compare.` : "No source: use add_mesh(path) from the agent, or update_layer."),
      row("opacity", numField("mesh.op", l.opacity as number, (v) => v !== null && upd({ opacity: v }), { min: 0, max: 1, step: 0.05 }), "of the contour lines in 2D and of the ghost in 3D"),
      row("contour every (m)", numField("mesh.ct", l.contour_m as number, (v) => v !== null && upd({ contour_m: v }), { min: 1 })),
    ),
    traceSection(l),
    section("Placement",
      row("island length (m)", numField("mesh.len", islandLen || null, (v) => v !== null && (islandLen = v), { nullable: true, placeholder: "scale so its long side is this" })),
      h("button", { onclick: () => islandLen > 0 && al({ island_length_m: islandLen }) }, "Scale to length"),
      row("scale", numField("mesh.sc", pl.scale, (v) => v !== null && al({ scale: v }), { min: 0 })),
      row("rotation (°)", numField("mesh.rot", pl.rotation_deg, (v) => v !== null && al({ rotation_deg: v }))),
      row("centre x (m)", numField("mesh.ox", pl.offset_m[0], (v) => v !== null && al({ offset: [v, pl.offset_m[1]], space: "m" }))),
      row("centre y (m)", numField("mesh.oy", pl.offset_m[1], (v) => v !== null && al({ offset: [pl.offset_m[0], v], space: "m" }))),
      row("sea level in mesh (m)", numField("mesh.sea", pl.sea_level_m, (v) => v !== null && al({ sea_level_m: v }))),
      row("vertical scale", numField("mesh.z", pl.z_scale, (v) => v !== null && al({ z_scale: v }), { min: 0 })),
      h("button", { onclick: () => void show() }, "Where is its coast?"),
      report,
    ),
  );
}

/** Buttons for starting the W2 layers (shown on the project panel). */
export function w2Section(): HTMLElement {
  return section("Guide, shore, spots",
    h("div", { class: "hint" }, "Guide mesh: a picture of the target to look at and place, never scored. Shore field: beaches, dunes and cliffs along the coast. Spot heights: pin the ground to a height at a point (Spot tool, T). Ridges: Ridge tool (G)."),
    h("div", { class: "btnrow" },
      h("button", { onclick: async () => {
        const v = await modal("Add guide mesh", [{ name: "path", label: "File (under the generator folder)", value: "" }, { name: "len", label: "Island length (m), blank = leave", value: "" }], "Add");
        if (!v || !v.path.trim()) return;
        const props: Record<string, unknown> = { path: v.path.trim() };
        if (v.len.trim() && Number(v.len) > 0) props.island_length_m = Number(v.len);
        if (await act("add_layer", { type: "mesh", name: "Guide mesh", props })) changed("project");
      } }, "Add guide mesh…"),
      h("button", { onclick: () => void act("add_item", { layer: "Shore", list_name: "segments", item: { from_t: 0, to_t: 1, kind: "beach" }, reason: "added a shore field" }) }, "Add shore field"),
    ),
  );
}
