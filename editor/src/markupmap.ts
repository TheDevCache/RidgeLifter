import { Feature } from "ol";
import { LineString, Point, Polygon } from "ol/geom";
import type { Coordinate } from "ol/coordinate";
import VectorLayer from "ol/layer/Vector";
import VectorSource from "ol/source/Vector";
import { Draw } from "ol/interaction";
import { Circle as CircleStyle, Fill, RegularShape, Stroke, Style, Text } from "ol/style";
import type { StyleLike } from "ol/style/Style";
import { call, ApiError } from "./api";
import { modal, toast } from "./dom";
import { S, type MarkupTool } from "./store";
import type { MarkupItem, XY } from "./types";

/** Markup on the 2D map: the person's notes and the agent's proposals, drawn from the markup layers of the document. */

export const markupSrc = new VectorSource();
export const MARKUP_TOOLS: { id: MarkupTool; label: string; title: string }[] = [
  { id: "mk_pen", label: "Pen", title: "markup: draw freehand on the map (a note for the agent)" },
  { id: "mk_line", label: "Line", title: "markup: draw a straight line (drag from one point to the other)" },
  { id: "mk_arrow", label: "Arrow", title: "markup: draw an arrow" },
  { id: "mk_poly", label: "Area", title: "markup: outline an area (click points, double-click to finish)" },
  { id: "mk_text", label: "Text", title: "markup: put a text label on the map" },
  { id: "mk_pin", label: "Pin", title: "markup: drop a numbered pin with a note" },
  { id: "mk_erase", label: "Eraser", title: "markup: rub out part of a pen or line stroke on the notes layer (drag); click an area, arrow or text to remove it whole. Never touches proposals or pins" },
];
export const isMarkupTool = (t: string): t is MarkupTool => t.startsWith("mk_");

const ALPHA: Record<string, number> = { open: 1, acknowledged: 0.75, done: 0.4 };

/** Group opacity is display only and per viewer: kept in the browser, multiplied into each layer's own opacity. */
const GKEY = "ridgelifter.groupOpacity";
export function groupOpacity(group: string | null): number {
  if (!group) return 1;
  try {
    const v = JSON.parse(localStorage.getItem(GKEY) || "{}")[group];
    return typeof v === "number" ? v : 1;
  } catch {
    return 1;
  }
}
export function setGroupOpacity(group: string, v: number): void {
  try {
    const o = JSON.parse(localStorage.getItem(GKEY) || "{}");
    o[group] = v;
    localStorage.setItem(GKEY, JSON.stringify(o));
  } catch {
    /* storage may be unavailable: the slider then only affects this page load */
  }
}

/** Pole of inaccessibility of a polygon ring (the point farthest from every edge), by grid refinement: where an area's label sits. */
export function poleOfInaccessibility(ring: XY[]): XY {
  const xs = ring.map((p) => p[0]);
  const ys = ring.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const inside = (x: number, y: number) => {
    let c = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
    }
    return c;
  };
  const edgeDist = (x: number, y: number) => {
    let d = Infinity;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [ax, ay] = ring[j], [bx, by] = ring[i];
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
      d = Math.min(d, Math.hypot(x - (ax + t * dx), y - (ay + t * dy)));
    }
    return d;
  };
  let best: XY = [(x0 + x1) / 2, (y0 + y1) / 2];
  let bestD = inside(best[0], best[1]) ? edgeDist(best[0], best[1]) : -1;
  let step = Math.max(x1 - x0, y1 - y0) / 8;
  let cx = [best[0]], cy = [best[1]];
  for (let gx = x0; gx <= x1; gx += step) for (let gy = y0; gy <= y1; gy += step) {
    if (!inside(gx, gy)) continue;
    const d = edgeDist(gx, gy);
    if (d > bestD) { bestD = d; best = [gx, gy]; }
  }
  for (let it = 0; it < 6; it++) {
    step /= 2;
    for (const [dx, dy] of [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 1], [0, -1], [1, 0], [-1, 0]]) {
      const x = best[0] + dx * step, y = best[1] + dy * step;
      if (!inside(x, y)) continue;
      const d = edgeDist(x, y);
      if (d > bestD) { bestD = d; best = [x, y]; }
    }
  }
  void cx; void cy;
  return best;
}

function rgba(hex: string, a: number): string {
  let h = hex.replace("#", "");
  if (h.length === 3) h = h.split("").map((c) => c + c).join("");
  const n = parseInt(h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

const LABEL_PX_PER_CHAR = 6.5;
const SHORT_LABEL = 28;

/** v8 A4: whether an item's text is written at this zoom. The item in focus or under the pointer is always written, in full; the rest only when the toggle says so and the item has room. */
function labelFor(f: any, text: string, res: number): string {
  if (!text) return "";
  const iid = f.get("iid") as string;
  if (iid === S.markupFocus || iid === S.markupHover) return text; // selection and hover: the whole text
  if (S.labels === "none") return "";
  if (S.labels === "selected") return S.selected && f.get("lid") === S.selected ? shorten(text) : "";
  const kind = f.get("kind") as string;
  const g = f.getGeometry();
  if (kind === "polygon") {
    const area = (g as Polygon).getArea();
    return Math.sqrt(area) / res >= Math.min(text.length, SHORT_LABEL) * LABEL_PX_PER_CHAR * 0.4 ? shorten(text) : "";
  }
  if (kind === "pin" || kind === "text") return shorten(text);
  return (g as LineString).getLength() / res >= Math.min(text.length, SHORT_LABEL) * LABEL_PX_PER_CHAR ? shorten(text) : ""; // a line label only where the line is long enough on screen
}

function shorten(t: string): string {
  return t.length > SHORT_LABEL ? `${t.slice(0, SHORT_LABEL - 1)}…` : t;
}

const STYLE_CACHE = new Map<string, Style[]>(); // v8 A4: the same look is one set of Style objects, not a new one per note per frame

function markupStyle(f: any, res: number): Style[] {
  const kind = f.get("kind") as string;
  if (kind === "arrow") return buildMarkupStyle(f, res); // an arrow head turns with its own line
  const text = labelFor(f, f.get("label") as string, res);
  const key = `${kind}|${f.get("colour")}|${f.get("status")}|${f.get("lopacity")}|${f.get("iid") === S.markupFocus ? 1 : 0}|${f.get("n")}|${text}`;
  let st = STYLE_CACHE.get(key);
  if (!st) {
    if (STYLE_CACHE.size > 6000) STYLE_CACHE.clear();
    st = buildMarkupStyle(f, res, text);
    STYLE_CACHE.set(key, st);
  }
  return st;
}

function buildMarkupStyle(f: any, res: number, label?: string): Style[] {
  const colour = f.get("colour") as string;
  const a = (ALPHA[f.get("status") as string] ?? 1) * ((f.get("lopacity") as number) ?? 1);
  const kind = f.get("kind") as string;
  const focus = f.get("iid") === S.markupFocus;
  const width = focus ? 6 : 3;
  const text = label ?? labelFor(f, f.get("label") as string, res);
  const stroke = new Stroke({ color: rgba(colour, a), width, lineDash: f.get("status") === "done" ? [8, 6] : undefined });
  const labelStyle = (txt: string, dx = 0, dy = -12) =>
    new Style({ text: new Text({ text: txt, font: "13px system-ui, sans-serif", fill: new Fill({ color: `rgba(255,255,255,${a})` }), stroke: new Stroke({ color: rgba(colour, 1), width: 3 }), offsetX: dx, offsetY: dy, textAlign: "left" }) });
  const out: Style[] = [];
  if (kind === "pin") {
    out.push(new Style({ image: new CircleStyle({ radius: focus ? 12 : 9, fill: new Fill({ color: rgba(colour, a) }), stroke: new Stroke({ color: "#000", width: 2 }) }), text: new Text({ text: String(f.get("n")), font: "bold 12px system-ui, sans-serif", fill: new Fill({ color: "#fff" }) }) }));
    if (text) out.push(labelStyle(text, 14, 0));
    return out;
  }
  if (kind === "text") {
    out.push(new Style({ image: new RegularShape({ points: 4, radius: 4, angle: Math.PI / 4, fill: new Fill({ color: rgba(colour, a) }) }) }));
    out.push(labelStyle(text || "(text)", 6, -10));
    return out;
  }
  if (kind === "polygon") {
    out.push(new Style({ stroke, fill: new Fill({ color: rgba(colour, a * 0.16) }) }));
    if (text) out.push(new Style({ geometry: (ft) => new Point(poleOfInaccessibility(((ft.getGeometry() as Polygon).getCoordinates()[0] as Coordinate[]).map((c) => [c[0], c[1]] as XY))), text: labelStyle(text, 0, 0).getText()! }));
    return out;
  }
  out.push(new Style({ stroke }));
  const g = f.getGeometry() as LineString;
  if (kind === "arrow") {
    const c = g.getCoordinates();
    if (c.length >= 2) {
      const [x1, y1] = c[c.length - 1];
      let k = c.length - 2;
      while (k > 0 && Math.hypot(x1 - c[k][0], y1 - c[k][1]) < 1e-6) k--;
      const ang = Math.atan2(y1 - c[k][1], x1 - c[k][0]);
      out.push(new Style({ geometry: new Point([x1, y1]), image: new RegularShape({ points: 3, radius: focus ? 11 : 9, rotation: Math.PI / 2 - ang, fill: new Fill({ color: rgba(colour, a) }) }) }));
    }
  }
  if (text) out.push(new Style({ geometry: (ft) => new Point(((ft as any).getGeometry() as LineString).getCoordinateAt(0.5)), text: labelStyle(text).getText()! })); // a function, so the Style is shared by every line that looks the same
  return out;
}

export const markupLayer = new VectorLayer({ source: markupSrc, style: markupStyle as StyleLike, zIndex: 18, declutter: true }); // v8 A4: not re-drawn during a pan or zoom

/** Rebuild the markup features from the document. */
let hoverRaf = 0;

/** v8 A4: the markup item under the pointer shows its text in full. One look-up per frame at most; nothing at all on a map with no markup. */
export function trackMarkupHover(m: { forEachFeatureAtPixel: (px: number[], cb: (f: any) => any, opt?: any) => any }, pixel: number[]): void {
  if (hoverRaf || markupSrc.getFeatures().length === 0) return;
  hoverRaf = requestAnimationFrame(() => {
    hoverRaf = 0;
    const f = m.forEachFeatureAtPixel(pixel, (ft: any) => ft, { layerFilter: (l: unknown) => l === markupLayer, hitTolerance: 6 });
    const id = f ? ((f.get("iid") as string) ?? null) : null;
    if (id !== S.markupHover) {
      S.markupHover = id;
      markupSrc.changed();
    }
  });
}

let markupSig = "";

/** What the markup features are made from, as one string: the features are rebuilt only when it changes (every edit by anyone re-reads the document, and 995 notes are not rebuilt for a change elsewhere). */
function signature(): string {
  const parts: string[] = [];
  for (const lay of S.project?.layers ?? []) {
    if (lay.type !== "markup" || !lay.visible) continue;
    parts.push(`${lay.id}|${lay.opacity}|${lay.group}|${groupOpacity(lay.group)}|${lay.hide_done}|${lay.colour}`);
    for (const it of lay.items as MarkupItem[]) parts.push(`${it.id}${it.status}${it.colour ?? ""}${it.text ?? it.label ?? ""}${it.kind}${it.points.length}:${it.points[0]}:${it.points[it.points.length - 1]}`);
  }
  return parts.join(";");
}

export function syncMarkup(): void {
  const sig = signature();
  if (sig === markupSig) return;
  markupSig = sig;
  markupSrc.clear();
  for (const lay of S.project?.layers ?? []) {
    if (lay.type !== "markup" || !lay.visible) continue;
    const lop = ((lay.opacity as number) ?? 1) * groupOpacity(lay.group);
    (lay.items as MarkupItem[]).forEach((it, i) => {
      if (lay.hide_done && it.status === "done") return;
      const p = it.points;
      let geom;
      if (it.kind === "pin" || it.kind === "text") geom = new Point(p[0]);
      else if (it.kind === "polygon") geom = new Polygon([[...p, p[0]]]);
      else geom = new LineString(p);
      markupSrc.addFeature(new Feature({ geometry: geom, iid: it.id, lid: lay.id, kind: it.kind, status: it.status, colour: it.colour || lay.colour, lopacity: lop, label: it.text || it.label, n: i + 1 }));
    });
  }
}

/** The Draw interaction for a markup tool; `done` is called once the item is stored. */
export function markupDraw(tool: MarkupTool, drawSrc: VectorSource, simplify: (p: XY[], tol: number) => XY[], resolution: () => number): Draw {
  const type = tool === "mk_pin" || tool === "mk_text" ? "Point" : tool === "mk_poly" ? "Polygon" : "LineString";
  const d = new Draw({ source: drawSrc, type, freehand: tool === "mk_pen" || tool === "mk_erase", maxPoints: tool === "mk_line" || tool === "mk_arrow" ? 2 : undefined });
  d.on("drawstart", () => drawSrc.clear());
  if (tool === "mk_erase") {
    // one drag = one history entry: the whole eraser path goes in a single call
    d.on("drawend", async (evt: any) => {
      const path = (evt.feature.getGeometry().getCoordinates() as Coordinate[]).map((c) => [c[0], c[1]] as XY);
      window.setTimeout(() => drawSrc.clear(), 0);
      try {
        const tl = markupTargetLayer();
        if (!tl) return toast(MARKUP_NEEDS_LAYER, "info", 2500);
        await call("markup", { action: "erase", args: { points: path, radius_m: S.eraserPx * resolution(), space: "m", layer: tl, any_markup: true }, reason: "erased markup" });
      } catch (e) {
        toast(e instanceof ApiError ? e.message : String(e), "error");
      }
    });
    return d;
  }
  d.on("drawend", async (evt: any) => {
    const geom = evt.feature.getGeometry();
    window.setTimeout(() => drawSrc.clear(), 0);
    let pts: XY[];
    if (type === "Point") pts = [(geom.getCoordinates() as Coordinate).slice(0, 2) as XY];
    else if (type === "Polygon") pts = (geom.getCoordinates()[0] as Coordinate[]).slice(0, -1).map((c) => [c[0], c[1]] as XY);
    else pts = (geom.getCoordinates() as Coordinate[]).map((c) => [c[0], c[1]] as XY);
    if (tool === "mk_pen") pts = simplify(pts, resolution() * 0.5); // v6 B14: keep the stroke as drawn (half a pixel)
    let text = "";
    if (tool === "mk_pin" || tool === "mk_text") {
      const v = await modal(tool === "mk_pin" ? "Pin a note" : "Text label", [{ name: "text", label: tool === "mk_pin" ? "Note" : "Text" }], "Add");
      if (!v || !v.text.trim()) return;
      text = v.text.trim();
    }
    try {
      await call("markup", { action: "add", reason: `marked up the map (${tool.slice(3)})`, args: { kind: tool.slice(3) === "poly" ? "polygon" : tool.slice(3), points: pts, space: "m", text, purpose: tool === "mk_pin" ? "pins" : "notes", ...(tool !== "mk_pin" && notesTarget() ? { layer: notesTarget() } : {}), colour: S.markupColour, exact_colour: true, drawn_on: overlayDrawnOn() } });
    } catch (e) {
      toast(e instanceof ApiError ? e.message : String(e), "error");
    }
  });
  return d;
}


/**: what the person was looking at when they drew: the visible solved reference overlay and its basis, so the agent takes the stroke as drawn. */
function overlayDrawnOn(): { reference: string; basis: string } | null {
  const l = S.project?.layers.find((x) => x.type === "reference" && x.visible && !!x.solve && (x.opacity as number) > 0.001);
  if (!l) return null;
  const ob = l.overlay_basis as { mode: string; terrain_hash?: string } | null | undefined;
  return { reference: l.id, basis: ob?.mode === "frozen" && ob.terrain_hash ? ob.terrain_hash : "live" };
}


/** v6 2.4: the layer a markup tool draws on is the SELECTED layer: one of the person's notes layers, or one of the agent's markup layers (the edit is recorded as the person's).
 *  Pins keep their own tool and layer. null = nothing suitable is selected, so the tools are greyed out. */
export function markupTargetLayer(): string | null {
  const l = S.selected ? S.project?.layers.find((x) => x.id === S.selected) : undefined;
  if (!l || l.type !== "markup" || l.purpose === "pins") return null;
  return l.id;
}
export const MARKUP_NEEDS_LAYER = "Select a notes layer (Markup tab) to draw";
const notesTarget = markupTargetLayer;
