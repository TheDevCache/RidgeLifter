/** v5 W1 editor pieces: vertex selection, merge / unmerge / zip, vertex heights, reverse direction, locked areas,
 *  the agent's limits and pending proposals. Kept in one file so props.ts, map.ts and main.ts only gain a call each. */
import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { h, toast } from "./dom";
import { refresh } from "./refresh";
import { S, changed } from "./store";
import type { Geometry, Layer, XY } from "./types";

type VSel = { lid: string; vid: string; idx: number };

function fail(e: unknown): void {
  toast(e instanceof ApiError ? e.message : String(e), "error");
}

async function act<K extends ToolName>(tool: K, args: ToolArgs[K]): Promise<boolean> {
  try {
    await call(tool, args);
    return true;
  } catch (e) {
    fail(e);
    await refresh();
    return false;
  }
}

function geomOf(id: string): Geometry | undefined {
  return S.geometry.find((g) => g.id === id);
}

// ----------------------------------------------------------------------------- vertex selection

/** Shift-click: toggle the drawn vertex of any visible layer nearest to c (world metres) in the selection. Returns true when a vertex was hit. */
export function toggleVertexAt(c: XY, res: number): boolean {
  let best: VSel | null = null;
  let bd = res * 10;
  for (const g of S.geometry) {
    if (!g.visible || !g.control || !g.vids) continue;
    g.control.forEach((p, i) => {
      const d = Math.hypot(p[0] - c[0], p[1] - c[1]);
      if (d < bd) {
        bd = d;
        best = { lid: g.id, vid: g.vids![i], idx: i };
      }
    });
  }
  if (!best) return false;
  const b: VSel = best;
  const at = S.selVerts.findIndex((v) => v.lid === b.lid && v.vid === b.vid);
  if (at >= 0) S.selVerts.splice(at, 1);
  else S.selVerts.push(b);
  changed("selection");
  return true;
}

/** v8 A3: the selection box: every drawn vertex of a visible layer inside [x0, y0, x1, y1] (world metres) joins the selection (Shift: added to it; otherwise it replaces it). */
export function selectVerticesIn(box: [number, number, number, number], add: boolean): void {
  const found: VSel[] = [];
  for (const g of S.geometry) {
    if (!g.visible || !g.control || !g.vids) continue;
    g.control.forEach((p, i) => {
      if (p[0] >= box[0] && p[0] <= box[2] && p[1] >= box[1] && p[1] <= box[3]) found.push({ lid: g.id, vid: g.vids![i], idx: i });
    });
  }
  const keep = add ? S.selVerts : [];
  S.selVerts = [...keep, ...found.filter((f) => !keep.some((k) => k.lid === f.lid && k.vid === f.vid))];
  changed("selection");
}

export function clearVertexSelection(): void {
  if (S.selVerts.length) {
    S.selVerts = [];
    changed("selection");
  }
}

export async function mergeSelected(): Promise<void> {
  if (S.selVerts.length < 2) return toast("Shift-click two or more vertices on different layers first", "error");
  const ok = await act("weld", { action: "merge", vertices: S.selVerts.map((v) => ({ layer: v.lid, vertex: v.vid })), reason: "merged vertices" });
  if (ok) {
    S.selVerts = [];
    changed("selection");
  }
}

export async function unmergeSelected(): Promise<void> {
  if (!S.selVerts.length) return toast("Shift-click a merged vertex first", "error");
  const v = S.selVerts[0];
  const ok = await act("weld", { action: "unmerge", vertex: { layer: v.lid, vertex: v.vid }, reason: "unmerged vertices" });
  if (ok) {
    S.selVerts = [];
    changed("selection");
  }
}

/** Handles to draw for the selected vertices (rings). Called by the map when it rebuilds the handles. */
export function selectedVertexPoints(): XY[] {
  const out: XY[] = [];
  for (const v of S.selVerts) {
    const g = geomOf(v.lid);
    const i = g?.vids?.indexOf(v.vid) ?? -1;
    if (g?.control && i >= 0) out.push(g.control[i]);
  }
  return out;
}

// ----------------------------------------------------------------------------- the layer panel section

function numInput(key: string, value: number | null | undefined, commit: (v: number | null) => void): HTMLInputElement {
  const el = h("input", { type: "number", "data-k": key, value: value === null || value === undefined ? "" : String(value), step: "any" });
  el.addEventListener("change", () => {
    if (el.value === "") return commit(null);
    const v = Number(el.value);
    if (Number.isFinite(v)) commit(v);
  });
  return el;
}

function prow(label: string, control: HTMLElement): HTMLElement {
  return h("label", { class: "prow" }, h("span", {}, label), control);
}

/** Vertex tools for a zone / island / paint layer: stable ids, merge, unmerge, zip, vertex heights, lock area. */
export function vertexSection(l: Layer, g: Geometry | undefined): HTMLElement | null {
  if (!g || !g.control || !g.vids) return null;
  const kids: (Node | null)[] = [];
  const mine = S.selVerts.filter((v) => v.lid === l.id);
  const welds = (g.welds ?? []).filter((w) => w).length;
  kids.push(h("div", { class: "hint" }, `Shift-click vertices (on this or any layer) to select them: ${S.selVerts.length} selected. M merges the selection into one shared point, U separates it. ${welds ? welds + " vertex(es) of this layer are merged (drawn as rings)." : ""}`));
  kids.push(
    h("div", { class: "row" },
      h("button", { disabled: S.selVerts.length < 2, onclick: () => void mergeSelected() }, "Merge (M)"),
      h("button", { disabled: !S.selVerts.length, onclick: () => void unmergeSelected() }, "Unmerge (U)"),
      h("button", { disabled: !S.selVerts.length, onclick: () => clearVertexSelection() }, "Clear"),
    ),
  );
  if (mine.length === 1) {
    const v = mine[0];
    const i = g.vids.indexOf(v.vid);
    if (i >= 0) {
      const p = g.control![i];
      kids.push(h("div", { class: "hint" }, `Vertex ${v.vid} (number ${i}) of ${l.name}`));
      kids.push(prow("x (m)", numInput("v.x", Math.round(p[0] * 100) / 100, (n) => n !== null && void act("update_item", { layer: l.id, path: `vertices[${v.vid}].x`, value: n }))));
      kids.push(prow("y (m)", numInput("v.y", Math.round(p[1] * 100) / 100, (n) => n !== null && void act("update_item", { layer: l.id, path: `vertices[${v.vid}].y`, value: n }))));
      if (l.type === "zone") {
        const cur = g.vtops ? g.vtops[i] : null;
        kids.push(prow("top height (m)", numInput("v.top", cur, (n) => n !== null && void act("update_item", { layer: l.id, path: `vertices[${v.vid}].top_m`, value: n, reason: "set a vertex height" }))));
      }
    }
  }
  if (l.type === "zone") {
    const sel = h("select", { "data-k": "top.mode" });
    for (const o of ["flat", "vertices"]) sel.append(h("option", { value: o, selected: (l.top ?? "flat") === o }, o === "flat" ? "flat (one height)" : "vertices (a height per vertex)"));
    sel.addEventListener("change", () => void act("update_layer", { layer: l.id, changes: { top: sel.value }, reason: "changed how the zone's top is set" }));
    kids.push(prow("top", sel));
    if ((l.top ?? "flat") === "vertices") kids.push(h("div", { class: "hint" }, "Select one vertex (Shift-click) to type its height. A vertex without a height uses the zone's height. Merged vertices share their height."));
  }
  // zip: mark the selected edges on one layer, select edges on another, zip
  const edges = S.selectedEdges;
  const mark = S.zipMark;
  kids.push(
    h("div", { class: "row" },
      h("button", { disabled: !edges.length, title: "Remember the selected edges (click an edge on the map; Shift-click extends a run)", onclick: () => { S.zipMark = { lid: l.id, edges: [...edges] }; changed("selection"); } }, mark && mark.lid === l.id ? `Marked ${mark.edges.length} edge(s)` : "Mark edges to zip"),
      h("button", {
        disabled: !mark || mark.lid === l.id || !edges.length,
        title: "Zip this layer's selected edges onto the marked edges of another layer: the borders coincide and stay together",
        onclick: async () => {
          if (!S.zipMark) return;
          const ok = await act("weld", { action: "zip", layer_a: S.zipMark.lid, edges_a: S.zipMark.edges, layer_b: l.id, edges_b: [...edges], reason: "zipped two borders" });
          if (ok) {
            S.zipMark = null;
            changed("selection");
          }
        },
      }, "Zip with marked"),
    ),
  );
  kids.push(
    h("div", { class: "row" },
      h("button", { title: "Lock the ground inside this outline against agent edits", onclick: () => void act("lock", { action: "add", points: g.control ?? [], space: "m", name: `Locked: ${l.name}`, reason: "locked an area" }) }, "Lock area to this outline"),
    ),
  );
  const box = h("div", { class: "psec" }, h("div", { class: "ptitle2" }, "Vertices (v5)"));
  for (const k of kids) if (k) box.append(k);
  return box;
}

/** A network's direction button. */
export function reverseButton(l: Layer): HTMLElement {
  return h("div", { class: "row" }, h("button", { title: "Make every link flow the other way", onclick: () => void act("edit_graph", { layer: l.id, op: "reverse", reason: "reversed the direction" }) }, "Reverse direction"));
}

// ----------------------------------------------------------------------------- project: limits, locked areas, proposals

export async function refreshProposals(): Promise<void> {
  try {
    const list = await call<any[]>("list_layers", { proposals: true });
    S.proposals = list.filter((p) => p.state === "pending");
  } catch {
    S.proposals = [];
  }
  changed("proposals", "project");
}

export function safetySection(): HTMLElement {
  const meta: any = S.project?.meta ?? {};
  const lim = meta.agent_limits as { max_layers: number | null; max_area_km2: number | null } | undefined;
  const areas = (meta.locked_areas ?? []) as { id: string; name: string; tolerance_m: number; by: string }[];
  const box = h("div", { class: "psec" }, h("div", { class: "ptitle2" }, "Agent guardrails (v5)"));
  const on = h("input", { type: "checkbox", checked: !!lim });
  on.addEventListener("change", () => void act("set_agent_limits", on.checked ? { max_layers: 3, max_area_km2: 2 } : { off: true }));
  box.append(prow("limit the agent", on));
  if (lim) {
    box.append(prow("max layers per edit", numInput("lim.layers", lim.max_layers, (n) => void act("set_agent_limits", { max_layers: n === null ? null : Math.round(n), max_area_km2: lim.max_area_km2 }))));
    box.append(prow("max area (km2)", numInput("lim.area", lim.max_area_km2, (n) => void act("set_agent_limits", { max_layers: lim.max_layers, max_area_km2: n }))));
    box.append(h("div", { class: "hint" }, "An agent edit above either limit is not applied; it waits here as a proposal for you to apply or reject."));
  }
  if (areas.length) {
    box.append(h("div", { class: "hint" }, "Locked areas (the agent cannot change the ground inside them):"));
    for (const a of areas) {
      box.append(h("div", { class: "row" }, h("span", {}, `${a.name} (${a.by}, ${a.tolerance_m} m)`), h("button", { onclick: () => void act("lock", { action: "remove", area: a.id, reason: "unlocked an area" }) }, "Unlock")));
    }
  }
  return box;
}

/** The bar under the toolbar while the agent has proposals waiting. */
export function renderProposalBar(): void {
  let bar = document.getElementById("proposalbar");
  if (!bar) {
    bar = h("div", { id: "proposalbar" });
    bar.style.cssText = "position:fixed;left:50%;transform:translateX(-50%);bottom:34px;z-index:50;background:#3a2a10;border:1px solid #ffb020;color:#ffe;padding:6px 10px;border-radius:6px;display:none;font-size:13px;max-width:70vw";
    document.body.append(bar);
  }
  const b = bar;
  b.textContent = "";
  if (!S.proposals.length) {
    b.style.display = "none";
    return;
  }
  b.style.display = "block";
  for (const p of S.proposals) {
    b.append(
      h("div", {},
        `Agent proposes (${p.tool}: ${(p.layers ?? []).join(", ")}, ${p.area_km2} km2) `,
        h("button", { onclick: async () => { await act("variants", { action: "apply", id: p.id }); await refreshProposals(); } }, "Apply"),
        h("button", { onclick: async () => { await act("variants", { action: "reject", id: p.id }); await refreshProposals(); } }, "Reject"),
      ),
    );
  }
}


// ----------------------------------------------------------------------------- the profile strip

/** Height along the selected layer's own line: the ground before it (grey), and the height after it (yellow), so editing a node shows what it does along the edge. */
export function profileSection(l: Layer): HTMLElement {
  const canvas = h("canvas", { width: 270, height: 100, "data-k": "layerprofile" });
  const note = h("div", { class: "hint" }, "");
  const box = h("div", { class: "psec" }, h("div", { class: "ptitle2" }, "Profile along its line"), canvas, note);
  call<{ chains: { label: string; distance_m: number[]; before_m: number[]; after_m: number[] }[] }>("sample", { at: "layer_profile", args: { layer: l.id } })
    .then((r) => {
      const g = canvas.getContext("2d")!;
      const W = canvas.width;
      const H = canvas.height;
      g.fillStyle = "#15181d";
      g.fillRect(0, 0, W, H);
      const ch = r.chains;
      if (!ch.length) return;
      const gap = 12;
      const total = ch.reduce((s, c) => s + c.distance_m[c.distance_m.length - 1], 0) + gap * (ch.length - 1);
      const all = ch.flatMap((c) => [...c.before_m, ...c.after_m]);
      const lo = Math.min(0, ...all);
      const hi = Math.max(...all, lo + 1);
      const pad = 6;
      const X = (d: number) => pad + (d / Math.max(total, 1)) * (W - 2 * pad);
      const Y = (v: number) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
      g.strokeStyle = "#3b6ea8";
      g.setLineDash([3, 3]);
      g.beginPath();
      g.moveTo(pad, Y(0));
      g.lineTo(W - pad, Y(0));
      g.stroke();
      g.setLineDash([]);
      let x0 = 0;
      for (const c of ch) {
        const xs = c.distance_m.map((d) => x0 + d);
        g.fillStyle = "rgba(120,130,140,0.45)";
        g.beginPath();
        g.moveTo(X(xs[0]), Y(lo));
        xs.forEach((d, i) => g.lineTo(X(d), Y(c.before_m[i])));
        g.lineTo(X(xs[xs.length - 1]), Y(lo));
        g.fill();
        g.strokeStyle = "#ffcf4a";
        g.lineWidth = 1.5;
        g.beginPath();
        xs.forEach((d, i) => (i ? g.lineTo(X(d), Y(c.after_m[i])) : g.moveTo(X(d), Y(c.after_m[i]))));
        g.stroke();
        x0 += c.distance_m[c.distance_m.length - 1] + gap;
      }
      g.fillStyle = "#9aa";
      g.font = "10px sans-serif";
      g.fillText(`${lo.toFixed(0)} to ${hi.toFixed(0)} m above sea`, pad, 11);
      note.textContent = `grey: the ground before this layer; yellow: after it. ${ch.length > 1 ? `${ch.length} lines, one after the other (${ch.map((c) => c.label).join(", ")}).` : ""}`;
    })
    .catch(() => {
      note.textContent = "";
    });
  return box;
}
