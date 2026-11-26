// The river / canyon panel: channel, bank and approach settings with a left and a right value, the cross-section drawn like the sketch with
// handles you can drag (the same edit as typing the value), and the long profile with the waterline, the bed and the ground.
import { call } from "./api";
import { h } from "./dom";
import { act, checkField, commonSection, evalInfo, numField, row, section, selField } from "./props";
import { changed, S } from "./store";
import type { Geometry, Layer } from "./types";
import { reverseButton } from "./selection_ui";

const STEP_KEYS = ["drop_m", "run_m", "pool_radius_m", "pool_depth_m", "lip_pool_radius_m", "lip_pool_depth_m"]; // a designed waterfall: its own group

interface Field {
  key: string;
  label: string;
  hint: string;
  kind: "num" | "enum" | "bool";
  enumKey?: "channel_shapes" | "bank_shapes" | "approach_shapes";
  sided?: boolean; // also as <key>_l / <key>_r
  nullable?: boolean;
  min?: number;
  max?: number;
}

const CHANNEL: Field[] = [
  { key: "channel_width_m", label: "width at the water (m)", hint: "the channel's width at the waterline", kind: "num", min: 0.1 },
  { key: "depth_m", label: "depth (m)", hint: "below the waterline, to the bed", kind: "num", min: 0 },
  { key: "shape", label: "shape", hint: "box: flat bed, steep walls; u: rounded; v: pointed; flat_bottom: broad flat bed", kind: "enum", enumKey: "channel_shapes" },
  { key: "wall_deg", label: "wall angle (°)", hint: "how steep the channel's walls are (box shape; the bank carries it up to the shelf)", kind: "num", sided: true, min: 20, max: 89 },
];
const BANK: Field[] = [
  { key: "bank_width_m", label: "width (m)", hint: "the flat shelf beside the water; 0 = none, the wall rises straight out of the water", kind: "num", sided: true, min: 0 },
  { key: "bank_height_m", label: "height above water (m)", hint: "how far the shelf stands above the waterline", kind: "num", sided: true, min: 0 },
  { key: "bank_shape", label: "shape", hint: "flat · beach (slopes to the water) · reeds (flat and low) · cut (steep)", kind: "enum", enumKey: "bank_shapes", sided: true },
  { key: "bank_auto", label: "follow the bends", hint: "a steep cut bank on the outside of a bend, a low gentle point bar on the inside", kind: "bool" },
];
const APPROACH: Field[] = [
  { key: "approach_width_m", label: "width (m)", hint: "the slope from the shelf up to the surrounding ground; 0 = a river across a plain", kind: "num", sided: true, min: 0 },
  { key: "approach_deg", label: "angle (°)", hint: "or set the slope's angle instead of its width (empty = use the width)", kind: "num", sided: true, nullable: true, min: 5, max: 89 },
  { key: "approach_shape", label: "shape", hint: "smooth · v · u · terraced · cliff · rough", kind: "enum", enumKey: "approach_shapes", sided: true },
  { key: "approach_fade_m", label: "fade into the ground (m)", hint: "how far beyond the slope the cut dies away", kind: "num", sided: true, min: 0 },
  { key: "levee", label: "may raise the ground", hint: "off: the approach only ever cuts. On: it may build a levee up to its profile", kind: "bool", sided: true },
];

type Setter = (patch: Record<string, unknown>) => Promise<boolean>;

/** One setting as a row. With `sided`, a shared value and a left and a right value (empty = the shared one). */
function fieldRow(f: Field, cur: Record<string, any>, inherit: Record<string, any>, set: Setter, prefix: string): HTMLElement {
  const S_ = S.schema!;
  const one = (key: string, placeholder: string, nullable: boolean) => {
    const v = cur[key];
    if (f.kind === "num")
      return numField(`${prefix}.${key}`, v as number | null | undefined, (x) => void set({ [key]: x }), { nullable, placeholder, min: f.min, max: f.max });
    if (f.kind === "bool") {
      const el = checkField(`${prefix}.${key}`, v === undefined ? !!inherit[key] : !!v, (x) => void set({ [key]: x }));
      return el;
    }
    const opts = (S_.network as any)[f.enumKey!] as string[];
    return selField(`${prefix}.${key}`, v === undefined || v === null ? "" : String(v), [["", placeholder ? `· ${placeholder}` : "inherit"], ...opts], (x) => void set({ [key]: x || null }));
  };
  const shared = one(f.key, String(inherit[f.key] ?? ""), f.nullable === true || prefix.startsWith("node"));
  if (!f.sided) return row(f.label, shared, f.hint);
  const ph = (s: string) => String(cur[f.key] ?? inherit[f.key + s] ?? inherit[f.key] ?? "");
  return h("label", { class: "prow", title: f.hint }, h("span", {}, f.label), h("span", { class: "trio" }, shared, one(f.key + "_l", ph("_l"), true), one(f.key + "_r", ph("_r"), true)));
}

const trioHeader = () => h("div", { class: "hint trio-head" }, "shared · left · right (left and right empty = the shared value; looking downstream, left is on your left)");

export function riverPanel(l: Layer, g: Geometry | undefined): HTMLElement {
  void g;
  const S_ = S.schema!;
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const wrap = h("div", {});
  const kind = l.kind as string;
  wrap.append(commonSection(l, kind === "canyon" ? "Canyon" : "River", upd));
  const dflt = S_.network.defaults[kind] ?? S_.network.defaults.river;
  const setDefaults: Setter = (patch) => upd({ defaults: patch });
  const cur = l.defaults ?? {};
  wrap.append(
    section("Channel (defaults for every node)",
      h("div", { class: "hint" }, "Everything is measured from the waterline. Direction is the flow: draw from the source toward the sea."),
      trioHeader(), ...CHANNEL.map((f) => fieldRow(f, cur, dflt, setDefaults, "defaults"))),
    section("Bank", ...BANK.map((f) => fieldRow(f, cur, dflt, setDefaults, "defaults"))),
    section("Approach", ...APPROACH.map((f) => fieldRow(f, cur, dflt, setDefaults, "defaults"))),
  );
  if (kind === "canyon")
    wrap.append(section("Valley (canyon)", ...["valley_depth_m", "valley_width_m", "valley_wall_m"].map((k) => row(k, numField(`defaults.${k}`, cur[k] as number | null, (v) => v !== null && void setDefaults({ [k]: v }), { min: 0, nullable: k === "valley_wall_m", placeholder: String(dflt[k] ?? "") })))));
  wrap.append(
    section("Behaviour",
      row("smooth", checkField("smooth", !!l.smooth, (v) => upd({ smooth: v })), "round the polyline with a spline"),
      row("min fall", numField("min_fall", l.min_fall, (v) => v !== null && upd({ min_fall: v }), { min: 0, step: 0.0001 }), "least fall of the water surface per metre of length (keeps the water moving)"),
      row("water surface", selField("grade", String(l.grade ?? "natural"), [["natural", "natural (follows the ground)"], ["even", "even (falls evenly between pinned nodes)"]], (v) => upd({ grade: v })), "even: the surface falls steadily between pinned nodes, the sources and the mouth (at sea level)"),
      row("max cut (m)", numField("max_cut_m", l.max_cut_m, (v) => v !== null && upd({ max_cut_m: v }), { min: 0 }), "a water surface forced further below the ground than this raises a warning"),
      row("cuts cells", checkField("partition_boundary", !!l.partition_boundary, (v) => upd({ partition_boundary: v })), "also use the centreline as a border of the partition (the island is cut along it)"),
      row("snap tolerance (m)", numField("snap_tolerance_m", l.snap_tolerance_m, (v) => v !== null && upd({ snap_tolerance_m: v }), { min: 0 })),
      row("paint surface", selField("surface", l.surface === null || l.surface === undefined ? "" : String(l.surface), [["", "none"], ...S_.paint.surfaces], (v) => upd({ surface: v || null })), "paints this surface along the channel"),
      evalInfo(l),
    ),
  );
  wrap.append(nodesSection(l, dflt, kind));
  wrap.append(reverseButton(l));
  const sel = ((l.nodes ?? []) as { id: string }[]).find((n) => n.id === S.selectedNode);
  wrap.append(section("Cross-section", sel ? crossSection(l, sel.id) : h("div", { class: "hint" }, "Select a node to see the river's cross-section there, and drag its handles.")));
  const canvas = h("canvas", { width: 270, height: 100, "data-k": "riverprofile" });
  wrap.append(section("Longitudinal profile", canvas, h("div", { class: "hint", "data-k": "rp-note" }, "")));
  call<any>("sample", { at: "river_profile", args: { layer: l.id } })
    .then((r) => {
      drawLongProfile(canvas, r);
      const note = canvas.parentElement?.querySelector('[data-k="rp-note"]') as HTMLElement | null;
      if (note) note.textContent = [r.links?.every((x: any) => x.monotone) ? "the water only falls" : "the water rises somewhere (grid resolution)", r.waterfalls?.length ? `${r.waterfalls.length} waterfall(s)` : "", r.forced_cuts?.length ? `${r.forced_cuts.length} forced cut(s)` : ""].filter(Boolean).join(" · ");
    })
    .catch(() => undefined);
  return wrap;
}

function nodesSection(l: Layer, dflt: Record<string, any>, kind: string): HTMLElement {
  const nodes = (l.nodes ?? []) as { id: string; [k: string]: any }[];
  const sel = nodes.find((n) => n.id === S.selectedNode);
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "Drag a node on the map to move it; drag a pale midpoint to add a node; Alt-click a node to delete it; click a node to select it."),
    h("div", { class: "nodes" }, ...nodes.map((n) => h("button", { class: n.id === S.selectedNode ? "on" : "", "data-node": n.id, onclick: () => { S.selectedNode = n.id === S.selectedNode ? null : n.id; changed("selection"); } }, n.id))),
  ];
  if (sel) {
    const path = `nodes[${sel.id}]`;
    const setNode: Setter = (patch) => {
      const clear = Object.keys(patch).filter((k) => patch[k] === null || patch[k] === "");
      const props = Object.fromEntries(Object.entries(patch).filter(([k]) => !clear.includes(k)));
      return act("update_item", { layer: l.id, path, value: { ...(Object.keys(props).length ? { props } : {}), ...(clear.length ? { clear } : {}) } });
    };
    kids.push(h("div", { class: "sub" }, `Node ${sel.id}: empty = inherit the defaults`), trioHeader());
    for (const f of [...CHANNEL, ...BANK, ...APPROACH]) kids.push(fieldRow(f, sel, { ...dflt, ...(l.defaults ?? {}) }, setNode, "node"));
    kids.push(row("deepest line", numField("node.thalweg", typeof sel.thalweg === "number" ? sel.thalweg : null, (v) => void setNode({ thalweg: v }), { nullable: true, min: -0.8, max: 0.8, step: 0.05, placeholder: String(typeof l.defaults?.thalweg === "number" ? l.defaults.thalweg : 0) }), "0 = centred; + toward the left bank, - the right (a fraction of the half width). Type auto in the defaults' JSON for 'toward the outer bank of each bend'"));
    kids.push(
      row("water surface (m)", numField("node.water_m", sel.water_m as number | null | undefined, (v) => void setNode({ water_m: v }), { nullable: true, placeholder: "graded" }), "pin the water surface at this height above sea level, e.g. a lake outlet or a waterfall lip; empty = graded from the ground"),
      kind === "canyon" ? row("valley depth (m)", numField("node.valley_depth_m", sel.valley_depth_m as number | null | undefined, (v) => void setNode({ valley_depth_m: v }), { nullable: true, placeholder: String(dflt.valley_depth_m ?? "") })) : null,
    );
    const stepRow = (k: string, label: string, hint: string, ph = "") =>
      row(label, numField(`node.${k}`, sel[k] as number | null | undefined, (v) => void setNode({ [k]: v }), { nullable: true, min: 0, placeholder: ph }), hint);
    kids.push(
      h("div", { class: "sub" }, "Waterfall step (empty = none): from this node the water surface falls by the drop over the run, then stays that low downstream."),
      stepRow("drop_m", "drop (m)", "the surface falls this much from this node: a designed waterfall, wherever the cliffs are"),
      sel.drop_m ? stepRow("run_m", "run (m)", "over this length; empty = a quarter of the drop, so it reads as a fall", String(Math.max(Number(sel.drop_m) * 0.25, 5))) : null,
      ...(sel.drop_m ? STEP_KEYS.slice(2).map((k) => stepRow(k, k.replace(/_/g, " ").replace(" m", " (m)"), "empty = automatic")) : []),
      h("div", { class: "btnrow" },
        h("button", { title: "move the node onto the sea shore within the snap tolerance", onclick: () => act("edit_graph", { layer: l.id, op: "snap", node: sel.id, to: "sea" }) }, "Snap to sea"),
        h("button", { title: "onto the nearest zone or island edge (a river over a cliff edge makes a waterfall)", onclick: () => act("edit_graph", { layer: l.id, op: "snap", node: sel.id, to: "zone_edge" }) }, "Snap to edge"),
        h("button", { title: "onto the nearest river (a confluence)", onclick: () => act("edit_graph", { layer: l.id, op: "snap", node: sel.id, to: "river" }) }, "Snap to river"),
      ),
      h("button", { class: "danger", onclick: () => { S.selectedNode = null; void act("remove_item", { layer: l.id, path, bridge: true }); } }, "Remove node"),
    );
  }
  kids.push(h("button", { title: "extend the mouth down to the sea along the ground (adds nodes)", onclick: () => act("edit_graph", { layer: l.id, op: "extend_to_sea" }) }, "Extend to sea"));
  return section("Nodes", ...kids);
}

// ----------------------------------------------------------------------------- the cross-section with handles

interface Handle {
  id: string;
  x: number; // metres across, left positive
  y: number; // metres above sea
  label: string;
  /** the settings this handle sets, from where it was dragged to (metres across, metres above sea) */
  patch: (x: number, y: number) => Record<string, number>;
}

const sideOf = (s: any, key: string, shared: any) => (s && s[key] !== null && s[key] !== undefined ? Number(s[key]) : Number(shared));

/** The handles of a section: channel width and depth, then per side the bank (width, height) and the approach (width). */
export function handlesOf(d: any): Handle[] {
  const hw = d.channel_width_m / 2;
  const W: number = d.water_m;
  const out: Handle[] = [
    { id: "depth", x: 0, y: d.bed_m, label: "depth", patch: (_x, y) => ({ depth_m: Math.max(0.1, W - y) }) },
    { id: "width_l", x: hw, y: W, label: "channel width", patch: (x) => ({ channel_width_m: Math.max(0.2, 2 * Math.abs(x)) }) },
    { id: "width_r", x: -hw, y: W, label: "channel width", patch: (x) => ({ channel_width_m: Math.max(0.2, 2 * Math.abs(x)) }) },
  ];
  for (const [sfx, sign] of [["_l", 1], ["_r", -1]] as const) {
    const s = sfx === "_l" ? d.left : d.right;
    const bw = Number(s.bank_width_m), bh = Number(s.bank_height_m);
    const run = bw > 0 && bh > 0 && s.bank_shape !== "beach" ? bh / Math.tan((Math.max(Number(s.wall_deg), 20) * Math.PI) / 180) : 0;
    const x0 = hw + run;
    if (bw > 0 && bh > 0) out.push({ id: "bank" + sfx, x: sign * (x0 + bw), y: W + bh, label: "bank", patch: (x, y) => ({ ["bank_width_m" + sfx]: Math.max(0, Math.abs(x) - x0), ["bank_height_m" + sfx]: Math.max(0, y - W) }) });
    const end = x0 + bw;
    if (s.approach_deg === null || s.approach_deg === undefined) {
      const pts: number[][] = d.points;
      const xa = sign * (end + Number(s.approach_width_m));
      const near = pts.reduce((a, p) => (Math.abs(p[0] - xa) < Math.abs(a[0] - xa) ? p : a), pts[0]);
      out.push({ id: "approach" + sfx, x: xa, y: near[1], label: "approach", patch: (x) => ({ ["approach_width_m" + sfx]: Math.max(0, Math.abs(x) - end) }) });
    }
  }
  return out;
}

function crossSection(l: Layer, nodeId: string): HTMLElement {
  const W = 270, H = 160;
  const canvas = h("canvas", { width: W, height: H, "data-k": "xsection" });
  const note = h("div", { class: "hint", "data-k": "xs-note" }, "…");
  let d: any = null;
  let handles: Handle[] = [];
  let dragging: Handle | null = null;
  let live: Record<string, number> | null = null;
  let x0 = -1, x1 = 1, y0 = 0, y1 = 1;
  const X = (x: number) => 6 + ((x - x0) / (x1 - x0)) * (W - 12);
  const Y = (y: number) => H - 14 - ((y - y0) / (y1 - y0)) * (H - 24);
  const unX = (px: number) => x0 + ((px - 6) / (W - 12)) * (x1 - x0);
  const unY = (py: number) => y0 + ((H - 14 - py) / (H - 24)) * (y1 - y0);

  const draw = () => {
    const g = canvas.getContext("2d")!;
    g.fillStyle = "#15181d";
    g.fillRect(0, 0, W, H);
    if (!d || !d.points) {
      g.fillStyle = "#9aa";
      g.fillText(d?.problem ?? "nothing to show", 6, 14);
      return;
    }
    const pts: number[][] = d.points;
    x0 = pts[0][0]; x1 = pts[pts.length - 1][0];
    const ys = pts.flatMap((p) => [p[1], p[2]]).concat([d.water_m, d.bed_m]);
    y0 = Math.min(...ys) - 1; y1 = Math.max(...ys) + 1;
    g.fillStyle = "#2b4a6b"; // the water: between the surface and the section, where the section is below it
    g.beginPath();
    pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(Math.min(p[2], d.water_m))) : g.moveTo(X(p[0]), Y(Math.min(p[2], d.water_m)))));
    for (let i = pts.length - 1; i >= 0; i--) g.lineTo(X(pts[i][0]), Y(d.water_m));
    g.fill();
    const line = (idx: number, col: string, w: number) => {
      g.strokeStyle = col; g.lineWidth = w; g.beginPath();
      pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[idx])) : g.moveTo(X(p[0]), Y(p[idx]))));
      g.stroke();
    };
    line(1, "#6b5d45", 1); // the ground as it was
    line(2, "#d8c9a0", 2); // the section
    g.setLineDash([3, 3]); g.strokeStyle = "#4aa8ff"; g.beginPath(); g.moveTo(X(x0), Y(d.water_m)); g.lineTo(X(x1), Y(d.water_m)); g.stroke(); g.setLineDash([]);
    for (const hd of handles) {
      g.fillStyle = hd === dragging ? "#ffd24a" : "#fff"; g.strokeStyle = "#000";
      g.beginPath(); g.arc(X(hd.x), Y(hd.y), 4, 0, Math.PI * 2); g.fill(); g.stroke();
    }
    g.fillStyle = "#9aa"; g.font = "10px sans-serif";
    g.fillText("left", 6, 11); g.fillText("right", W - 30, 11);
    g.fillText(`${y1.toFixed(0)} m`, 6, H - 3);
  };

  const pick = (ev: PointerEvent) => {
    const r = canvas.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W, py = ((ev.clientY - r.top) / r.height) * H;
    return { px, py, hit: handles.find((hd) => Math.hypot(X(hd.x) - px, Y(hd.y) - py) < 8) ?? null };
  };
  canvas.addEventListener("pointerdown", (ev) => {
    const { hit } = pick(ev);
    if (!hit) return;
    dragging = hit; live = null;
    canvas.setPointerCapture(ev.pointerId);
    draw();
  });
  canvas.addEventListener("pointermove", (ev) => {
    const { px, py, hit } = pick(ev);
    canvas.style.cursor = dragging || hit ? "grab" : "default";
    if (!dragging) return;
    dragging.x = unX(px); dragging.y = unY(py);
    live = dragging.patch(dragging.x, dragging.y);
    note.textContent = Object.entries(live).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(" · ");
    draw();
  });
  canvas.addEventListener("pointerup", () => {
    const patch = live;
    dragging = null; live = null;
    if (patch) void act("update_item", { layer: l.id, path: `nodes[${nodeId}]`, value: { props: Object.fromEntries(Object.entries(patch).map(([k, v]) => [k, Math.round(v * 10) / 10])) } });
    else draw();
  });

  call<any>("sample", { at: "line", args: { layer: l.id, node: nodeId } })
    .then((r) => {
      d = r.cross_section;
      handles = d && d.points ? handlesOf(d) : [];
      note.textContent = d && d.points ? `water ${d.water_m} m · bed ${d.bed_m} m · ${d.channel_width_m} m wide, ${d.depth_m} m deep. Drag a handle to change the river here.` : String(d?.problem ?? "");
      draw();
    })
    .catch(() => { note.textContent = "could not read the cross-section"; });
  void sideOf;
  return h("div", { class: "xsection" }, canvas, note);
}

// ----------------------------------------------------------------------------- the long profile

export function drawLongProfile(canvas: HTMLCanvasElement, r: any): void {
  const g = canvas.getContext("2d")!;
  const W = canvas.width, H = canvas.height;
  g.fillStyle = "#15181d";
  g.fillRect(0, 0, W, H);
  const links = (r.links ?? []) as { points: number[][] }[];
  const ter: number[][] = [], water: number[][] = [], bed: number[][] = [];
  let off = 0;
  for (const lk of links) {
    for (const p of lk.points) {
      ter.push([off + p[0], p[3]]);
      water.push([off + p[0], p[1]]);
      bed.push([off + p[0], p[2]]);
    }
    off += lk.points.length ? lk.points[lk.points.length - 1][0] : 0;
  }
  if (!ter.length) {
    g.fillStyle = "#9aa";
    g.fillText(r.problem ?? "nothing to show", 6, 14);
    return;
  }
  const x1 = Math.max(...ter.map((p) => p[0]), 1);
  const ys = [...ter, ...water, ...bed].map((p) => p[1]);
  const y0 = Math.min(...ys), y1 = Math.max(...ys, y0 + 1);
  const X = (x: number) => 6 + (x / x1) * (W - 12);
  const Y = (y: number) => H - 6 - ((y - y0) / (y1 - y0)) * (H - 12);
  const line = (pts: number[][], col: string, w: number) => {
    g.strokeStyle = col; g.lineWidth = w; g.beginPath();
    pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))));
    g.stroke();
  };
  line(ter, "#8c7a5a", 1.5);
  line(bed, "#2b4a6b", 1.5);
  line(water, "#4aa8ff", 2);
  g.fillStyle = "#9aa";
  g.font = "10px sans-serif";
  g.fillText(`${y1.toFixed(0)} m`, 6, 11);
  g.fillText(`${y0.toFixed(0)} m   ·   ${(x1 / 1000).toFixed(2)} km   ·   bright blue = water, dark blue = bed, brown = ground`, 6, H - 8);
}
