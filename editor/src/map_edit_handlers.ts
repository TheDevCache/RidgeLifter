// What happens when a drawing or a drag on the map ends: each tool turns it into an engine call (split out of map.ts).
import { Feature } from "ol";
import { Polygon, LineString, Point } from "ol/geom";
import type { Coordinate } from "ol/coordinate";
import { Fill, Stroke, Style, Text } from "ol/style";
import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { toast } from "./dom";
import { refresh } from "./refresh";
import { S, changed, extentM } from "./store";
import type { XY } from "./types";
import { footPoints, type RidgeNode } from "./feature_panels";
import { drawSrc, geomOf, map, measureSrc, simplify, syncSelection } from "./map";
import { setStatusExtra } from "./map_status";

export function uniqueName(base: string): string {
  const names = new Set(S.project!.layers.map((l) => l.name));
  let n = 1;
  while (names.has(`${base} ${n}`)) n++;
  return `${base} ${n}`;
}

export async function createAndSelect<K extends ToolName>(tool: K, args: ToolArgs[K], keepTool = false): Promise<void> {
  window.setTimeout(() => drawSrc.clear(), 0);
  if (!keepTool) {
    S.tool = "select";
    changed("tool");
  }
  try {
    const r = await call<{ layer_id: string }>(tool, args);
    await refresh();
    S.selected = r.layer_id;
    S.selectedEdges = [];
    S.selectedNode = null;
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

export async function onHillEnd(evt: any): Promise<void> {
  const c = (evt.feature.getGeometry() as Point).getCoordinates();
  const r = Math.max(extentM() / 30, 200);
  await createAndSelect("add_layer", { type: "hill", name: uniqueName("Hill"), points: [[c[0], c[1]]], space: "m", props: { radius_m: Math.round(r), height_m: Math.round(r * 0.25) }, reason: "placed a hill" });
}

export async function onNetworkEnd(evt: any): Promise<void> {
  const pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  if (pts.length < 2) return toast("a line needs at least 2 points", "error");
  const kind = S.tool;
  const label = kind === "river" ? "River" : kind === "canyon" ? "Canyon" : "Path";
  await createAndSelect("add_layer", { type: "network", name: uniqueName(label), points: pts, space: "m", props: { kind }, reason: `drew a ${kind}` });
}

/** Ridge tool: a new ridge from the clicked tops, or (when the line starts on a node of the selected ridge) a fork from that node. */
/** Lock tool: draw a polygon; the agent may not change the ground inside it. */
export async function onLockEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  const pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  window.setTimeout(() => drawSrc.clear(), 0);
  if (pts.length < 3) return toast("a locked area needs at least 3 points", "error");
  S.tool = "select";
  changed("tool");
  try {
    await call("lock", { action: "add", points: pts, space: "m", name: uniqueName("Locked"), reason: "locked an area" });
    toast("area locked: the agent can no longer change the ground inside it (unlock it in the project panel)", "info", 5000);
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 8000);
  }
}

/** Valley / Cliff tools: a new line layer from the clicked points, or (starting on a node of the selected line) a fork from that node. */
export async function onLineEnd(evt: any): Promise<void> {
  const kind = S.tool === "cliff" ? "cliff" : "valley";
  const pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  window.setTimeout(() => drawSrc.clear(), 0);
  if (pts.length < 2) return toast(`a ${kind} needs at least 2 points: click along it, double-click to end`, "error");
  const res = map!.getView().getResolution() ?? 1;
  const sel = geomOf(S.selected);
  const start = sel?.type === "line" ? ((sel.nodes ?? []) as RidgeNode[]).find((n) => Math.hypot(n.x - pts[0][0], n.y - pts[0][1]) < res * 12) : undefined;
  try {
    if (sel && start) {
      let from = start.id;
      for (const q of pts.slice(1)) {
        const r = await call<{ node: string }>("add_item", { layer: sel.id, list_name: "nodes", item: { x: q[0], y: q[1], space: "m", from_node: from }, reason: `forked the ${sel.line_kind ?? "line"}` });
        from = r.node;
      }
      await refresh();
      return;
    }
    S.tool = "select";
    changed("tool");
    const ext = extentM();
    const r = await call<{ layer_id: string }>("add_layer", { type: "line", name: uniqueName(kind === "cliff" ? "Cliff" : "Valley"), points: pts, space: "m", props: { kind, defaults: { width_m: Math.round(ext / (kind === "cliff" ? 20 : 15)) } }, reason: `drew a ${kind}` });
    await refresh();
    S.selected = r.layer_id;
    S.selectedNode = null;
    S.selectedEdges = [];
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

/** Dune crest tool: a crest on the selected Dunes layer (a fork when the line starts on one of its nodes). */
export async function onDuneCrestEnd(evt: any): Promise<void> {
  const pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  window.setTimeout(() => drawSrc.clear(), 0);
  const sel = geomOf(S.selected);
  if (!sel || sel.type !== "dunes") return toast("select a Dunes layer first (draw one with Shift+D), then trace its crests", "error");
  if (sel.locked) return toast("the layer is locked", "error");
  const res = map!.getView().getResolution() ?? 1;
  const start = ((sel.nodes ?? []) as RidgeNode[]).find((n) => Math.hypot(n.x - pts[0][0], n.y - pts[0][1]) < res * 12);
  try {
    if (start) {
      if (pts.length < 2) return toast("click along the crest, double-click to end", "error");
      let from = start.id;
      for (const q of pts.slice(1)) {
        const r = await call<{ node: string }>("add_item", { layer: sel.id, list_name: "nodes", item: { x: q[0], y: q[1], space: "m", from_node: from }, reason: "forked a dune crest" });
        from = r.node;
      }
    } else {
      if (pts.length < 2) return toast("a crest needs at least 2 points: click along it, double-click to end", "error");
      await call("add_item", { layer: sel.id, list_name: "crests", item: { points: pts, space: "m" }, reason: "traced a dune crest" });
    }
    await refresh();
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

export async function onRidgeEnd(evt: any): Promise<void> {
  const pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  window.setTimeout(() => drawSrc.clear(), 0);
  if (pts.length < 2) return toast("a ridge needs at least 2 points: click the tops, double-click to end", "error");
  const res = map!.getView().getResolution() ?? 1;
  const sel = geomOf(S.selected);
  const start = sel?.type === "ridge" ? ((sel.nodes ?? []) as RidgeNode[]).find((n) => Math.hypot(n.x - pts[0][0], n.y - pts[0][1]) < res * 12) : undefined;
  try {
    if (sel && start) {
      let from = start.id;
      for (const q of pts.slice(1)) {
        const r = await call<{ node: string }>("add_item", { layer: sel.id, list_name: "nodes", item: { x: q[0], y: q[1], space: "m", from_node: from }, reason: "forked the ridge" });
        from = r.node;
      }
      await refresh();
      return;
    }
    S.tool = "select";
    changed("tool");
    const ext = extentM();
    const r = await call<{ layer_id: string }>("add_layer", { type: "ridge", name: uniqueName("Ridge"), points: pts, space: "m", props: { defaults: { width_m: Math.round(ext / 12) } }, reason: "drew a ridge" });
    await refresh();
    S.selected = r.layer_id;
    S.selectedNode = null;
    S.selectedEdges = [];
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

/** Spot tool: pin the ground at the clicked point to the height it has now (change it in the panel or by dragging). */
export async function onSpotEnd(evt: any): Promise<void> {
  const c = (evt.feature.getGeometry() as Point).getCoordinates();
  window.setTimeout(() => drawSrc.clear(), 0);
  try {
    const sel = S.project!.layers.find((l) => l.id === S.selected);
    const layer = sel && sel.type === "spots" ? sel.name : S.project!.layers.find((l) => l.type === "spots")?.name ?? "Spot heights";
    const p = await call<any[]>("sample", { at: "points", args: { points: [[c[0], c[1]]], space: "m" } });
    const r = await call<{ spot: string; layer: string }>("add_item", { layer, list_name: "spots", item: { x: c[0], y: c[1], space: "m", height_m: Math.round(p[0].height_m), radius_m: Math.round(Math.max(extentM() / 60, 100)) }, reason: "pinned a spot height" });
    await refresh();
    S.selected = S.project!.layers.find((l) => l.name === r.layer)?.id ?? S.selected;
    S.selectedNode = r.spot;
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

export async function onPartitionEnd(evt: any): Promise<void> {
  const pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  window.setTimeout(() => drawSrc.clear(), 0);
  if (pts.length < 2) return toast("a border needs at least 2 points", "error");
  try {
    const sel = S.project!.layers.find((l) => l.id === S.selected);
    let target = sel && sel.type === "partition" ? sel.id : S.project!.layers.find((l) => l.type === "partition")?.id;
    if (!target) {
      const r = await call<{ layer_id: string }>("add_layer", { type: "partition", name: uniqueName("Borders"), reason: "started region borders" });
      target = r.layer_id;
    }
    await call("add_item", { layer: target, list_name: "lines", item: { points: pts, space: "m" }, reason: "drew a border" });
    await refresh();
    S.selected = target;
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

export async function onPaintEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  const pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  if (pts.length < 3) return toast("a shape needs at least 3 points", "error");
  await createAndSelect("add_layer", { type: "paint", name: uniqueName(`Paint ${S.paintSurface}`), points: pts, space: "m", props: { surface: S.paintSurface }, reason: `painted ${S.paintSurface}` });
}

export async function onDunesEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  const pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  if (pts.length < 3) return toast("a footprint needs at least 3 points", "error");
  await createAndSelect("add_layer", { type: "dunes", name: uniqueName("Dunes"), points: pts, space: "m", shape_kind: "polygon", reason: "drew a dune field" });
}

export async function onReliefEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  const pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  if (pts.length < 3) return toast("a mask needs at least 3 points", "error");
  const mesh = (S.project?.layers ?? []).find((x) => x.type === "mesh");
  await createAndSelect("add_layer", { type: "relief", name: uniqueName("Relief"), points: pts, space: "m", shape_kind: "polygon", ...(mesh ? { props: { mesh: mesh.name } } : {}), reason: "drew a relief mask" });
}

export async function onDeckEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  const pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  if (pts.length < 3) return toast("a deck needs at least 3 points", "error");
  let top = 50;
  try {
    const cx = pts.reduce((a, q) => a + q[0], 0) / pts.length;
    const cy = pts.reduce((a, q) => a + q[1], 0) / pts.length;
    const r = await call<any[]>("sample", { at: "points", args: { points: [[cx, cy]], space: "m" } });
    top = Math.round((r[0].height_m as number) + 8); // a first guess: a little above the ground at the middle
  } catch {
    /* the default top stands */
  }
  await createAndSelect("add_layer", { type: "deck", name: uniqueName("Deck"), points: pts, space: "m", shape_kind: "polygon", props: { top_m: top }, reason: "drew a deck" });
}

export async function onBrushEnd(evt: any): Promise<void> {
  const res = map!.getView().getResolution() ?? 1;
  let pts: XY[] = (evt.feature.getGeometry() as LineString).getCoordinates().map((c) => [c[0], c[1]] as XY);
  pts = simplify(pts, res * 2);
  window.setTimeout(() => drawSrc.clear(), 0);
  const sel = S.project!.layers.find((l) => l.id === S.selected);
  const stroke = { points: pts, radius_m: S.brush.radius_m, hardness: S.brush.hardness };
  if (sel && sel.type === "paint") {
    await createAndSelect("add_item", { layer: sel.id, list_name: "strokes", item: { ...stroke, space: "m" }, reason: `brushed ${S.paintSurface}` }, true);
  } else {
    await createAndSelect("add_layer", { type: "paint", name: uniqueName(`Paint ${S.paintSurface}`), props: { surface: S.paintSurface, strokes: [stroke] }, reason: `brushed ${S.paintSurface}` }, true);
  }
}

/** A handle (hill centre / radius, network node / link midpoint) was dragged: the matching engine call. */
export async function onHandleEnd(evt: any): Promise<void> {
  const f = evt.features.item(0) as Feature<Point>;
  const c = f.getGeometry()!.getCoordinates();
  // OpenLayers reports a translate on every pointer-up over a handle, even a plain click: a click is the click handler's business
  const moved = Math.hypot(evt.coordinate[0] - evt.startCoordinate[0], evt.coordinate[1] - evt.startCoordinate[1]);
  if (moved < (map!.getView().getResolution() ?? 1) * 3) {
    syncSelection();
    return;
  }
  const g = geomOf(f.get("lid"));
  const role = f.get("role");
  if (!g) return;
  try {
    if (role === "center") await call("update_layer", { layer: g.id, changes: { center: [c[0], c[1]] }, reason: "moved the hill" });
    else if (role === "radius" && g.center) {
      const a = Math.hypot(c[0] - g.center[0], c[1] - g.center[1]);
      await call("update_layer", { layer: g.id, changes: { radius_m: Math.max(10, Math.round(a / Math.sqrt(g.elongation_eff ?? 1))) }, reason: "resized the hill" });
    } else if (role === "dmid") {
      const link = f.get("link") as [string, string];
      const r = await call<{ node: string }>("edit_graph", { layer: g.id, op: "split", from_node: link[0], to_node: link[1], x: c[0], y: c[1], space: "m", reason: "added a crest node" });
      S.selectedNode = r.node;
      changed("selection");
    } else if (role === "dtop") await call("update_item", { layer: g.id, path: `nodes[${f.get("nid")}]`, value: { x: c[0], y: c[1], space: "m" }, reason: "moved a crest node" });
    else if (role === "lmid") {
      const link = f.get("link") as [string, string];
      const r = await call<{ node: string }>("edit_graph", { layer: g.id, op: "split", from_node: link[0], to_node: link[1], x: c[0], y: c[1], space: "m", reason: "added a line node" });
      S.selectedNode = r.node;
      changed("selection");
    } else if (role === "ltop") await call("update_item", { layer: g.id, path: `nodes[${f.get("nid")}]`, value: { x: c[0], y: c[1], space: "m" }, reason: "moved a line node" });
    else if (role === "rmid") {
      const link = f.get("link") as [string, string];
      const r = await call<{ node: string }>("edit_graph", { layer: g.id, op: "split", from_node: link[0], to_node: link[1], x: c[0], y: c[1], space: "m", reason: "added a ridge node" });
      S.selectedNode = r.node;
      changed("selection");
    } else if (role === "rtop") await call("update_item", { layer: g.id, path: `nodes[${f.get("nid")}]`, value: { x: c[0], y: c[1], space: "m" }, reason: "moved a ridge top" });
    else if (role === "rbot") await call("update_item", { layer: g.id, path: `nodes[${f.get("nid")}]`, value: { bx: c[0], by: c[1], space: "m" }, reason: "moved a ridge foot" });
    else if (role === "rwidth") {
      const n = ((g.nodes ?? []) as RidgeNode[]).find((q) => q.id === f.get("nid"));
      if (n) {
        const fp = footPoints(g, n);
        await call("update_item", { layer: g.id, path: `nodes[${n.id}]`, value: { width_m: Math.max(1, Math.round(2 * Math.hypot(c[0] - fp.centre[0], c[1] - fp.centre[1]))) }, reason: "set a ridge width" });
      }
    } else if (role === "spot") await call("update_item", { layer: g.id, path: `spots[${f.get("sid")}]`, value: { x: c[0], y: c[1], space: "m" }, reason: "moved a spot height" });
    else if (role === "pvert" || role === "pmid") {
      const ln = g.lines?.find((x) => x.id === f.get("line"));
      if (ln) {
        const pts = ln.points.map((q) => [q[0], q[1]] as XY);
        if (role === "pvert") pts[f.get("idx") as number] = [c[0], c[1]];
        else pts.splice(f.get("idx") as number, 0, [c[0], c[1]]);
        await call("update_item", { layer: g.id, path: `lines[${ln.id}]`, value: { points: pts, space: "m" }, reason: role === "pvert" ? "moved a border point" : "added a border point" });
      }
    } else if (role === "node") await call("update_item", { layer: g.id, path: `nodes[${f.get("nid")}]`, value: { x: c[0], y: c[1], space: "m" } });
    else if (role === "mid") {
      const link = f.get("link") as [string, string];
      await call("edit_graph", { layer: g.id, op: "split", from_node: link[0], to_node: link[1], x: c[0], y: c[1], space: "m" });
    }
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
  }
}

export async function onMeasureEnd(evt: any): Promise<void> {
  const line = evt.feature.getGeometry() as LineString;
  const c = line.getCoordinates();
  const len = line.getLength();
  measureSrc.getFeatures().filter((f) => f.get("measure")).forEach((f) => measureSrc.removeFeature(f));
  const label = new Feature({ geometry: new Point(line.getCoordinateAt(0.5)), measure: true });
  label.setStyle(new Style({ text: new Text({ text: `${len.toFixed(0)} m`, font: "bold 13px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "#000", width: 4 }), offsetY: -12 }) }));
  measureSrc.addFeature(label);
  try {
    const p = await call<any[]>("sample", { at: "points", args: { points: c.map((q) => [q[0], q[1]]), space: "m" } });
    const dh = p[1].height_m - p[0].height_m;
    const slope = (Math.atan2(Math.abs(dh), len) * 180) / Math.PI;
    setStatusExtra(`measure: ${len.toFixed(0)} m, height ${p[0].height_m.toFixed(1)} → ${p[1].height_m.toFixed(1)} m (Δ ${dh.toFixed(1)} m, mean slope ${slope.toFixed(1)}°)`);
    label.setStyle(new Style({ text: new Text({ text: `${len.toFixed(0)} m   Δh ${dh.toFixed(0)} m   ${slope.toFixed(1)}°`, font: "bold 13px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "#000", width: 4 }), offsetY: -12 }) }));
  } catch {
    /* the number of metres is still shown */
  }
}


