// Clicking on the map: select, add, delete, probe (split out of map.ts).
import { Point } from "ol/geom";
import type { Coordinate } from "ol/coordinate";
import { call, ApiError } from "./api";
import { toast } from "./dom";
import { S, changed } from "./store";
import type { Geometry, XY } from "./types";
import { toggleVertexAt } from "./selection_ui";
import { type RidgeNode } from "./feature_panels";
import { geomOf, handleSrc, hooks, map, mapIntercept, midHandles, polygonOf } from "./map";

// ----------------------------------------------------------------------------- clicking and hovering

export function distToSegment(p: Coordinate, a: XY, b: XY): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 === 0 ? 0 : Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

export function edgeNear(g: Geometry, c: Coordinate, tol: number): number | null {
  if (!g.n_edges) return null; // hills and networks have no numbered edges
  let best = Infinity;
  let id: number | null = null;
  for (let k = 0; k < g.outline.length - 1; k++) {
    const d = distToSegment(c, g.outline[k], g.outline[k + 1]);
    if (d < best) {
      best = d;
      id = g.outline_edge_ids[k];
    }
  }
  return best <= tol ? id : null;
}

/** Alt-click on a handle deletes that vertex (done here rather than by OL's Modify so it is one engine call, remove_item). */
export async function deleteVertexAt(c: Coordinate, res: number): Promise<void> {
  const g = geomOf(S.selected);
  if (!g || !g.control || g.locked) return;
  let best = -1;
  let bd = res * 12;
  g.control.forEach((p, i) => {
    const d = Math.hypot(p[0] - c[0], p[1] - c[1]);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  if (best < 0) return;
  try {
    await call("remove_item", { layer: g.id, path: `vertices[${best}]` });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}

export async function deleteNodeAt(g: Geometry, c: Coordinate, res: number): Promise<void> {
  const node = (g.nodes ?? []).find((n) => Math.hypot(n.x - c[0], n.y - c[1]) < res * 10);
  if (!node || g.locked) return;
  try {
    await call("remove_item", { layer: g.id, path: `nodes[${node.id}]`, bridge: true });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}

export function onClick(evt: any): void {
  hooks.lastClick = { coordinate: evt.coordinate, pixel: evt.pixel };
  if (mapIntercept.fn?.(evt.coordinate)) return;
  const res = map!.getView().getResolution() ?? 1;
  if (S.tool === "select" && evt.originalEvent.altKey) {
    const gn = geomOf(S.selected);
    if (gn?.type === "ridge" && !gn.locked) {
      const n = ((gn.nodes ?? []) as RidgeNode[]).find((q) => Math.hypot(q.x - evt.coordinate[0], q.y - evt.coordinate[1]) < res * 10);
      if (n) void call("remove_item", { layer: gn.id, path: `nodes[${n.id}]`, bridge: true }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
    } else if (gn?.type === "dunes" && !gn.locked && (gn.nodes ?? []).length) {
      const n = ((gn.nodes ?? []) as RidgeNode[]).find((q) => Math.hypot(q.x - evt.coordinate[0], q.y - evt.coordinate[1]) < res * 10);
      if (n) void call("remove_item", { layer: gn.id, path: `nodes[${n.id}]`, bridge: true }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
      else void deleteVertexAt(evt.coordinate, res);
    } else if (gn?.type === "line" && !gn.locked) {
      const n = ((gn.nodes ?? []) as RidgeNode[]).find((q) => Math.hypot(q.x - evt.coordinate[0], q.y - evt.coordinate[1]) < res * 10);
      if (n) void call("remove_item", { layer: gn.id, path: `nodes[${n.id}]`, bridge: true }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
    } else if (gn?.type === "spots" && !gn.locked) {
      const n = (gn.points ?? []).find((q) => Math.hypot(q.x - evt.coordinate[0], q.y - evt.coordinate[1]) < res * 10);
      if (n) void call("remove_item", { layer: gn.id, path: `spots[${n.id}]` }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
    } else if (gn?.type === "network") void deleteNodeAt(gn, evt.coordinate, res);
    else void deleteVertexAt(evt.coordinate, res);
    return;
  }
  if (S.tool !== "select") return;
  const c: Coordinate = evt.coordinate;
  if (evt.originalEvent.shiftKey && toggleVertexAt([c[0], c[1]], res)) return; // v5 2.3: Shift-click a vertex = select it for merge / unmerge
  const sel = geomOf(S.selected);
  if (sel && sel.visible && !sel.locked && sel.type === "dunes" && (sel.nodes ?? []).length) {
    const dn = ((sel.nodes ?? []) as RidgeNode[]).find((n) => Math.hypot(n.x - c[0], n.y - c[1]) < res * 10);
    if (dn) {
      S.selectedNode = S.selectedNode === dn.id ? null : dn.id;
      changed("selection");
      return;
    }
    const dm = handleSrc.getFeatures().find((f) => f.get("role") === "dmid" && Math.hypot((f.getGeometry() as Point).getCoordinates()[0] - c[0], (f.getGeometry() as Point).getCoordinates()[1] - c[1]) < res * 8);
    if (dm) {
      const link = dm.get("link") as [string, string];
      void call("edit_graph", { layer: sel.id, op: "split", from_node: link[0], to_node: link[1], reason: "added a crest node" }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
      return;
    }
  }
  if (sel && sel.visible && !sel.locked && (sel.type === "ridge" || sel.type === "line" || sel.type === "spots")) {
    const hit = sel.type === "ridge" || sel.type === "line" ? ((sel.nodes ?? []) as RidgeNode[]).find((n) => Math.hypot(n.x - c[0], n.y - c[1]) < res * 10) : (sel.points ?? []).find((p) => Math.hypot(p.x - c[0], p.y - c[1]) < res * 10);
    if (hit) {
      S.selectedNode = S.selectedNode === hit.id ? null : hit.id;
      changed("selection");
      return;
    }
    if (sel.type === "ridge" || sel.type === "line") {
      const mid = handleSrc.getFeatures().find((f) => f.get("role") === (sel.type === "line" ? "lmid" : "rmid") && Math.hypot((f.getGeometry() as Point).getCoordinates()[0] - c[0], (f.getGeometry() as Point).getCoordinates()[1] - c[1]) < res * 8);
      if (mid) {
        const link = mid.get("link") as [string, string];
        void call("edit_graph", { layer: sel.id, op: "split", from_node: link[0], to_node: link[1], reason: "added a line node" }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
        return;
      }
    }
  }
  if (sel && sel.visible && !sel.locked && sel.type === "network") {
    const node = (sel.nodes ?? []).find((n) => Math.hypot(n.x - c[0], n.y - c[1]) < res * 9);
    if (node) {
      S.selectedNode = S.selectedNode === node.id ? null : node.id;
      changed("selection");
      return;
    }
    const mid = handleSrc.getFeatures().find((f) => f.get("role") === "mid" && Math.hypot((f.getGeometry() as Point).getCoordinates()[0] - c[0], (f.getGeometry() as Point).getCoordinates()[1] - c[1]) < res * 8);
    if (mid) {
      const mc = (mid.getGeometry() as Point).getCoordinates();
      const link = mid.get("link") as [string, string];
      void call("edit_graph", { layer: sel.id, op: "split", from_node: link[0], to_node: link[1], x: mc[0], y: mc[1], space: "m" }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
      return;
    }
  }
  if (sel && sel.visible && sel.control && !sel.locked) {
    const mi = midHandles.findIndex((m) => Math.hypot(m[0] - c[0], m[1] - c[1]) < res * 8);
    const nearVtx = sel.control.some((p) => Math.hypot(p[0] - c[0], p[1] - c[1]) < res * 8);
    if (mi >= 0 && !nearVtx) {
      void call("add_item", { layer: sel.id, list_name: "vertices", item: { after: mi, x: midHandles[mi][0], y: midHandles[mi][1], space: "m" } }).catch((e) => toast(e instanceof ApiError ? e.message : String(e), "error"));
      return;
    }
  }
  if (sel && sel.visible) {
    // a click on an edge of the selected layer selects that edge (shift: extend to a range)
    const e = edgeNear(sel, c, res * 8);
    if (e !== null) {
      const polyInside = polygonOf(sel)?.intersectsCoordinate(c);
      const nearVertex = (sel.control ?? []).some((p) => Math.hypot(p[0] - c[0], p[1] - c[1]) < res * 10);
      if (!nearVertex || !polyInside) {
        if (evt.originalEvent.shiftKey && S.selectedEdges.length) {
          const a0 = S.selectedEdges[S.selectedEdges.length - 1];
          const lo = Math.min(a0, e);
          const hi = Math.max(a0, e);
          S.selectedEdges = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
        } else S.selectedEdges = [e];
        changed("selection");
        return;
      }
    }
  }
  const layers = S.project!.layers;
  for (let i = layers.length - 1; i >= 0; i--) {
    const g = geomOf(layers[i].id);
    if (!g || !g.visible) continue;
    let hit = false;
    if (g.type === "ridge") hit = (g.crest_lines ?? []).some((ln) => ln.some((p, k) => k > 0 && distToSegment(c, ln[k - 1], p) < res * 8));
    else if (g.type === "line") hit = (g.line_chains ?? []).some((ln) => ln.some((p, k) => k > 0 && distToSegment(c, ln[k - 1], p) < res * 8));
    else if (g.type === "spots") hit = (g.points ?? []).some((p) => Math.hypot(p.x - c[0], p.y - c[1]) < res * 10);
    else if (g.type === "shore" || g.type === "mesh") hit = false;
    else if (g.type === "network") hit = (g.polylines ?? []).some((pl) => pl.points.some((p, k) => k > 0 && distToSegment(c, pl.points[k - 1], p) < res * 8));
    else {
      const poly = polygonOf(g);
      hit = !!poly && poly.intersectsCoordinate(c);
      if (!hit && g.strokes) hit = g.strokes.some((st) => st.points.some((p, k) => (k > 0 ? distToSegment(c, st.points[k - 1], p) : Math.hypot(c[0] - p[0], c[1] - p[1])) < Math.max(st.radius_m, res * 6)));
    }
    if (hit) {
      if (S.selected !== g.id) {
        S.selected = g.id;
        S.selectedEdges = [];
        S.selectedNode = null;
        changed("selection");
      }
      return;
    }
  }
  S.selected = null;
  S.selectedEdges = [];
  S.selectedNode = null;
  changed("selection");
}


