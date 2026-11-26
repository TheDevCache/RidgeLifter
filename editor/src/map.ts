import { Collection, Feature, Map as OLMap, View } from "ol";
import { Polygon, LineString, Point, MultiPoint, MultiLineString } from "ol/geom";
import type { Coordinate } from "ol/coordinate";
import { defaults as defaultControls } from "ol/control/defaults";
import { defaults as defaultInteractions } from "ol/interaction/defaults";
import ImageLayer from "ol/layer/Image";
import VectorLayer from "ol/layer/Vector";
import ImageStatic from "ol/source/ImageStatic";
import VectorSource from "ol/source/Vector";
import { Draw, DragBox, DragPan, Modify, Snap, Translate } from "ol/interaction";
import type MapBrowserEvent from "ol/MapBrowserEvent";
import { never, primaryAction } from "ol/events/condition";
import { addProjection } from "ol/proj";
import Projection from "ol/proj/Projection";
import { Circle as CircleStyle, Fill, Stroke, Style, Text } from "ol/style";
import type { StyleLike } from "ol/style/Style";
import { call, ApiError } from "./api";
import { toast } from "./dom";
import { refresh } from "./refresh";
import { S, changed, extentM, onChange } from "./store";
import type { Geometry, XY } from "./types";
import { isMarkupTool, markupDraw, markupLayer, syncMarkup, markupSrc, trackMarkupHover } from "./markupmap";
import { selectedVertexPoints } from "./selection_ui";
import { footPoints, type RidgeNode } from "./feature_panels";
import { controlStyle, edgeLabelStyle, handleStyle, outlineStyle, warnStyle } from "./map_styles";
import { onBrushEnd, onDuneCrestEnd, onDunesEnd, onHandleEnd, onHillEnd, onLineEnd, onLockEnd, onMeasureEnd, onNetworkEnd, onPaintEnd, onPartitionEnd, onReliefEnd, onDeckEnd, onRidgeEnd, onSpotEnd } from "./map_edit_handlers";
import { onPointerMove } from "./map_status";
import { onClick } from "./map_click";
import { loadBaseRaster, makeImageLayer, scheduleDetail, scheduleRaster } from "./map_raster";
import { selectVerticesIn } from "./selection_ui";

// ---------------------------------------------------------------------------------------------
// One OpenLayers view whose projection IS world metres (x east, y north, origin south-west).
// Every layer, raster or vector, lives in it, and there is no hand-written screen<->world mapping
// anywhere in the editor: pixels convert to metres only through OpenLayers' own functions.
// ---------------------------------------------------------------------------------------------

export let map: OLMap | null = null;
export let proj: Projection | null = null;
let builtFor = 0;

const outlineSrc = new VectorSource();
const controlSrc = new VectorSource();
const edgeLabelSrc = new VectorSource();
const edgeHiSrc = new VectorSource();
const snapSrc = new VectorSource();
const markSrc = new VectorSource();
const lockSrc = new VectorSource(); // v5 2.6: locked areas, hatched
const meshSrc = new VectorSource(); // v5 W2: the guide mesh's contour lines
export const drawSrc = new VectorSource();
export const handleSrc = new VectorSource();
const handleCollection = new Collection<Feature>(); // kept only to know what handles exist; Translate must NOT be given it (it would move them all together)
const handleLayer = new VectorLayer({ source: handleSrc, style: handleStyle as StyleLike, zIndex: 14, updateWhileInteracting: true });


/** The reference picker listens to map clicks through this (it returns true when it used the click). */
export const mapIntercept = { fn: null as null | ((c: Coordinate) => boolean) };

/** v8 A3: the map pans with the RIGHT or MIDDLE button (and a finger); the left button belongs to the tools. */
function panCondition(e: MapBrowserEvent<any>): boolean {
  const oe = e.originalEvent as PointerEvent;
  if (oe.pointerType && oe.pointerType !== "mouse") return true;
  return oe.button === 1 || oe.button === 2 || (oe.buttons & 6) !== 0;
}

/** Arrow keys in the 2D view: pan by a tenth of what is on screen. */
export function nudgeView(dir: "left" | "right" | "up" | "down"): boolean {
  if (!map) return false;
  const v = map.getView();
  const c = v.getCenter();
  const size = map.getSize();
  const res = v.getResolution();
  if (!c || !size || !res) return false;
  const dx = dir === "left" ? -1 : dir === "right" ? 1 : 0;
  const dy = dir === "down" ? -1 : dir === "up" ? 1 : 0;
  v.setCenter([c[0] + dx * size[0] * res * 0.1, c[1] + dy * size[1] * res * 0.1]);
  return true;
}

export function zoomView(dir: 1 | -1): void {
  if (!map) return;
  const v = map.getView();
  const res = v.getResolution();
  if (res) v.setResolution(res * (dir > 0 ? 0.8 : 1.25));
}

let lastGeometry: Geometry[] = [];

export const hooks = { lastClick: null as null | { coordinate: Coordinate; pixel: number[] } };

// ----------------------------------------------------------------------------- map construction

function buildMap(target: HTMLElement): void {
  const ext = extentM();
  const mpp = S.project!.world.metres_per_pixel;
  const pad = ext * 0.15;
  proj = new Projection({ code: `WORLD-${ext}`, units: "m", extent: [-mpp / 2, -mpp / 2, ext + mpp / 2, ext + mpp / 2], getPointResolution: (r) => r });
  addProjection(proj);
  builtFor = ext;
  const view = new View({
    projection: proj,
    center: [ext / 2, ext / 2],
    resolution: ext / 700,
    extent: [-pad, -pad, ext + pad, ext + pad],
    showFullExtent: true, // without it OpenLayers will not zoom out far enough to show the whole map height in a wide pane
    minResolution: ((ext * 1.4) / 400 / 2 ** Math.ceil(Math.log2((ext * 1.4) / 400 / Math.min(mpp / 8, 0.25)))) * 0.999, // v8 D3: close enough that the visible ground spans under 500 m on any map (where the Detail toggle asks for a finer grid). OpenLayers rounds the range down to whole zoom levels, hence the powers of two
    maxResolution: (ext * 1.4) / 400,
    constrainResolution: false,
  });
  if (!map) {
    map = new OLMap({
      target,
      view,
      controls: defaultControls({ attribution: false, rotate: false }),
      interactions: defaultInteractions({ doubleClickZoom: false, altShiftDragRotate: false, pinchRotate: false, dragPan: false }).extend([new DragPan({ condition: panCondition })]),
      layers: [
        new VectorLayer({ source: lockSrc, zIndex: 8, style: lockStyle as StyleLike }),
        new VectorLayer({ source: meshSrc, zIndex: 9, style: meshStyle as StyleLike }),
        new VectorLayer({ source: outlineSrc, style: outlineStyle as StyleLike, zIndex: 10, declutter: true }), // v8 A4: not re-drawn during a pan or zoom (thousands of features: the drawn picture is moved instead and re-drawn once the move ends)
        new VectorLayer({ source: edgeHiSrc, zIndex: 11, style: new Style({ stroke: new Stroke({ color: "#ff6b1a", width: 5 }) }) }),
        new VectorLayer({ source: controlSrc, style: controlStyle as StyleLike, zIndex: 12, updateWhileInteracting: true }),
        handleLayer,
        new VectorLayer({ source: edgeLabelSrc, style: edgeLabelStyle as StyleLike, zIndex: 13 }),
        markupLayer,
        new VectorLayer({ source: markSrc, zIndex: 20, style: warnStyle }),
        new VectorLayer({ source: drawSrc, zIndex: 21, style: new Style({ stroke: new Stroke({ color: "#37e", width: 2 }), fill: new Fill({ color: "rgba(60,120,255,0.15)" }), image: new CircleStyle({ radius: 4, fill: new Fill({ color: "#37e" }) }) }) }),
      ],
    });
  } else {
    map.setView(view);
  }
  wireMap();
}

let wired = false;
let userMoved = false;
function wireMap(): void {
  if (wired || !map) return;
  wired = true;
  const m = map;
  // the pane changes size when the toolbar wraps, the 3D pane opens, or the window is resized: tell OpenLayers
  const host = m.getTargetElement();
  // until the person has panned or zoomed, a resized pane keeps showing the whole map
  const touch = () => { userMoved = true; };
  m.on("pointerdrag", touch);
  m.getViewport().addEventListener("wheel", touch, { passive: true });
  if (host && typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      m.updateSize();
      if (!userMoved) fitAll();
    }).observe(host);
  }
  m.getViewport().addEventListener("contextmenu", (ev) => ev.preventDefault()); // v8 A3: the right button pans; no browser menu over the map
  m.on("click", onClick);
  m.on("pointermove", onPointerMove);
  m.on("pointermove", (e: any) => { if (!e.dragging) trackMarkupHover(m, e.pixel); });
  m.on("moveend", () => {
    updateSnapTolerance();
    scheduleDetail();
  });
  setupInteractions();
}

export function initMap(target: HTMLElement): void {
  onChange((what) => {
    if (!S.project) return;
    if (!map || builtFor !== extentM()) {
      buildMap(target);
      loadBaseRaster(true);
      fitAll();
    }
    if (what.has("project")) syncMarkup(); // markupmap skips the rebuild when no markup item changed (v8 A4)
    if (what.has("markupfocus") || what.has("labels")) {
      markupSrc.changed();
      outlineSrc.changed();
    }
    // v8 A2/A4: a refresh that read again only the layers an edit touched hands over the SAME geometry objects for all the others; their features are already on the map
    const sameGeometry = S.geometry.length === lastGeometry.length && S.geometry.every((g, i) => g === lastGeometry[i]);
    lastGeometry = S.geometry;
    const redraw = !sameGeometry || what.has("selection") || what.has("tool");
    if (what.has("layout")) window.setTimeout(() => map?.updateSize(), 0);
    if (what.has("geometry") || what.has("project")) {
      if (redraw) syncOutlines();
      syncLocks();
      void syncMeshContours();
      scheduleRaster();
    }
    if (what.has("selection") || what.has("geometry")) {
      if (what.has("selection") && !what.has("geometry")) syncOutlines(); // a selected spots layer shows its radius rings
      if (redraw || what.has("selection")) syncSelection();
    }
    if (what.has("warnings") || what.has("geometry")) syncWarnings();
    if (what.has("view")) scheduleRaster();
    if (what.has("detail")) scheduleDetail();
    if (what.has("tool")) setupInteractions();
    if (what.has("snap")) updateSnapState();
    outlineLayerChanged();
  });
}

export function getMap(): OLMap | null {
  return map;
}
export function fitAll(): void {
  if (!map) return;
  map.updateSize(); // the cached size can be stale if the layout changed since the map was created
  const ext = extentM();
  map.getView().fit([0, 0, ext, ext], { padding: [20, 20, 20, 20], duration: 0 });
}
export function focusOn(x: number, y: number, zoomTo?: number): void {
  if (!map) return;
  const v = map.getView();
  v.animate({ center: [x, y], resolution: zoomTo ?? Math.min(v.getResolution() ?? 1e9, extentM() / 1400), duration: 250 });
}

/** The coordinate functions the editor uses; both are OpenLayers' own. Exposed for the round-trip test. */
export const coords = {
  pixelToWorld(px: number[]): Coordinate | null {
    return map ? map.getCoordinateFromPixel(px) : null;
  },
  worldToPixel(c: Coordinate): number[] | null {
    return map ? map.getPixelFromCoordinate(c) : null;
  },
};

// ----------------------------------------------------------------------------- features from the document

export function geomOf(id: string | null): Geometry | undefined {
  return id ? S.geometry.find((g) => g.id === id) : undefined;
}

export function polygonOf(g: Geometry): Polygon | null {
  if (!g.outline?.length) return null;
  return new Polygon([g.outline, ...(g.outline_holes ?? [])]);
}

let hatch: CanvasPattern | null = null;
function lockStyle(f: any): Style[] {
  if (!hatch) {
    const c = document.createElement("canvas");
    c.width = c.height = 12;
    const g = c.getContext("2d")!;
    g.strokeStyle = "rgba(255,120,60,0.85)";
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(0, 12);
    g.lineTo(12, 0);
    g.moveTo(-3, 3);
    g.lineTo(3, -3);
    g.moveTo(9, 15);
    g.lineTo(15, 9);
    g.stroke();
    hatch = g.createPattern(c, "repeat");
  }
  const poly = f.getGeometry() as Polygon;
  return [
    new Style({ fill: new Fill({ color: (hatch as any) ?? "rgba(255,120,60,0.2)" }), stroke: new Stroke({ color: "rgba(255,120,60,0.95)", width: 2, lineDash: [8, 4] }) }),
    new Style({ geometry: () => poly.getInteriorPoint(), text: new Text({ text: `🔒 ${f.get("name")}`, font: "bold 11px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "rgba(120,40,0,0.95)", width: 3 }), overflow: true }) }),
  ];
}

/** Locked areas (project.meta.locked_areas) as hatched polygons. */
function syncLocks(): void {
  lockSrc.clear();
  const areas = ((S.project?.meta as any)?.locked_areas ?? []) as { id: string; name: string; points: XY[] }[];
  for (const a of areas) if (a.points.length >= 3) lockSrc.addFeature(new Feature({ geometry: new Polygon([[...a.points, a.points[0]]]), name: a.name, aid: a.id }));
}

function meshStyle(f: any): Style[] {
  const op = f.get("op") as number;
  if (f.get("label")) {
    return [new Style({ text: new Text({ text: f.get("label"), font: "11px sans-serif", fill: new Fill({ color: `rgba(255,255,255,${Math.min(1, op + 0.2)})` }), stroke: new Stroke({ color: "rgba(0,0,0,0.8)", width: 3 }), overflow: true }) })];
  }
  if (f.get("coast")) return [new Style({ stroke: new Stroke({ color: `rgba(90,200,255,${op})`, width: 1.8, lineDash: [6, 4] }) })];
  return [new Style({ stroke: new Stroke({ color: `rgba(255,236,190,${op})`, width: f.get("major") ? 1.6 : 0.8 }) })];
}

let meshKey = "";
/** The guide mesh's contours and coast as a 2D overlay (labelled). Refetched only when a mesh layer's own settings or the world change. */
async function syncMeshContours(): Promise<void> {
  const meshes = (S.project?.layers ?? []).filter((l) => l.type === "mesh" && l.visible && l.source);
  const key = JSON.stringify(meshes.map((l) => [l.id, l.source, l.axis, l.units_m, l.place, l.contour_m, l.opacity])) + JSON.stringify(S.project?.world);
  if (key === meshKey) return;
  meshKey = key;
  meshSrc.clear();
  for (const l of meshes) {
    try {
      const r = await call<any>("render", { view: "mesh_contours", args: { layer: l.id } });
      if (key !== meshKey) return;
      const op = Math.min(Math.max(Number(l.opacity ?? 0.5), 0.05), 1);
      const major = Math.max(1, Math.round(500 / (r.interval_m || 100)));
      r.levels.forEach((lv: any, k: number) => {
        const segs: number[][] = lv.segments;
        const isMajor = Math.round(lv.level_m / r.interval_m) % major === 0;
        meshSrc.addFeature(new Feature({ geometry: new MultiLineString(segs.map((s) => [[s[0], s[1]], [s[2], s[3]]])), op, major: isMajor }));
        const n = Math.min(3, segs.length);
        for (let i = 0; i < n; i++) {
          const sg = segs[Math.floor(((i + 0.5) / n) * segs.length)];
          meshSrc.addFeature(new Feature({ geometry: new Point([(sg[0] + sg[2]) / 2, (sg[1] + sg[3]) / 2]), label: `${Math.round(lv.level_m)} m`, op }));
        }
        void k;
      });
      if (r.coast?.length) meshSrc.addFeature(new Feature({ geometry: new MultiLineString(r.coast.map((s: number[]) => [[s[0], s[1]], [s[2], s[3]]])), op, coast: true }));
    } catch (e) {
      toast(`guide mesh '${l.name}': ${e instanceof ApiError ? e.message : String(e)}`, "error", 8000);
    }
  }
}

function ringAround(c: XY, r: number): XY[] {
  return Array.from({ length: 49 }, (_, i) => [c[0] + r * Math.cos((i / 48) * 2 * Math.PI), c[1] + r * Math.sin((i / 48) * 2 * Math.PI)] as XY);
}

function syncOutlines(): void {
  outlineSrc.clear();
  for (const g of S.geometry) {
    if (!g.visible) continue;
    if (g.type === "network") {
      (g.polylines ?? []).forEach((pl, k) => {
        if (pl.points.length > 1) outlineSrc.addFeature(new Feature({ geometry: new LineString(pl.points), lid: g.id, name: g.name, nkind: g.kind, first: k === 0 }));
      });
      addDeckJoins(g);
      continue;
    }
    if (g.type === "partition") {
      for (const ln of g.lines ?? []) if (ln.points.length > 1) outlineSrc.addFeature(new Feature({ geometry: new LineString(ln.points), lid: g.id, name: g.name, pline: true, line: ln.id }));
      for (const c of g.cells ?? []) if (c.label && c.outline.length > 3) outlineSrc.addFeature(new Feature({ geometry: new Polygon([c.outline]), lid: g.id, name: c.zone ? `${c.label} · ${c.zone}` : c.label, cell: c.label }));
      continue;
    }
    if (g.type === "ridge") {
      (g.crest_lines ?? []).forEach((ln) => ln.length > 1 && outlineSrc.addFeature(new Feature({ geometry: new LineString(ln), lid: g.id, name: g.name, rcrest: true })));
      (g.foot_lines ?? []).forEach((ln) => ln.length > 1 && outlineSrc.addFeature(new Feature({ geometry: new LineString(ln), lid: g.id, name: g.name, rfoot: true })));
      continue;
    }
    if (g.type === "line") {
      (g.line_chains ?? []).forEach((ln) => ln.length > 1 && outlineSrc.addFeature(new Feature({ geometry: new LineString(ln), lid: g.id, name: g.name, lcrest: true, lkind: g.line_kind })));
      continue;
    }
    if (g.type === "spots") {
      if (g.id !== S.selected) continue; // v6 G19: a spots layer's markers and rings show only while that layer is selected
      for (const p of g.points ?? []) {
        outlineSrc.addFeature(new Feature({ geometry: new Point([p.x, p.y]), lid: g.id, name: g.name, spot: true, h: p.height_m }));
        outlineSrc.addFeature(new Feature({ geometry: new Polygon([ringAround([p.x, p.y], p.radius_m)]), lid: g.id, spotring: true }));
      }
      continue;
    }
    if (g.type === "shore" || g.type === "mesh") continue;
    if (g.type === "dunes") {
      for (const c of g.crests ?? []) if (c.points.length > 1) outlineSrc.addFeature(new Feature({ geometry: new LineString(c.points), lid: g.id, name: g.name, dcrest: true, gen: c.generated }));
      // the wind arrow (always) and, while the layer is selected, the size gradient as faint cells
      if (g.wind) {
        const len = Math.max(extentM() / 14, 300);
        const a = (g.wind.toward_deg * Math.PI) / 180;
        const [x0, y0] = g.wind.at;
        outlineSrc.addFeature(new Feature({ geometry: new LineString([[x0 - Math.sin(a) * len / 2, y0 - Math.cos(a) * len / 2], [x0 + Math.sin(a) * len / 2, y0 + Math.cos(a) * len / 2]]), lid: g.id, name: g.name, dwind: true, ang: Math.PI / 2 - Math.atan2(Math.cos(a), Math.sin(a)) }));
      }
      if (g.grow && g.id === S.selected) {
        const [bx0, by0, bx1, by1] = g.grow.bbox;
        const n = g.grow.n;
        const dx = (bx1 - bx0) / (n - 1), dy = (by1 - by0) / (n - 1);
        g.grow.s.forEach((rowS, ri) => rowS.forEach((s, ci) => {
          const cx = bx0 + ci * dx, cy = by1 - ri * dy;
          outlineSrc.addFeature(new Feature({ geometry: new Polygon([[[cx - dx / 2, cy - dy / 2], [cx + dx / 2, cy - dy / 2], [cx + dx / 2, cy + dy / 2], [cx - dx / 2, cy + dy / 2], [cx - dx / 2, cy - dy / 2]]]), lid: g.id, dgrow: s }));
        }));
      }
      if (g.grow_line && g.grow_line.length > 1 && g.id === S.selected) outlineSrc.addFeature(new Feature({ geometry: new LineString(g.grow_line), lid: g.id, name: g.name, dgrowline: true }));
    }
    for (const st of g.strokes ?? []) outlineSrc.addFeature(new Feature({ geometry: new LineString(st.points), lid: g.id, name: g.name, stroke: true, radius: st.radius_m }));
    const poly = polygonOf(g);
    if (!poly) continue;
    const f = new Feature({ geometry: poly, lid: g.id, name: g.name });
    if (g.type === "deck") {
      f.set("deck", true);
      f.set("deckinfo", `${g.deck_kind ?? "deck"}${g.form === "slab" && g.thickness_m ? ` · ${g.thickness_m} m thick` : ""}`);
      if (g.form === "slab") (g.top_heights ?? []).forEach((h, k) => h !== null && deckVertexLabel(g, k, h));
    }
    outlineSrc.addFeature(f);
  }
}

/** v8: a road node pinned to a deck (`meets` its edge, or running `under` it) is joined to that deck by a dashed line, so a road that is meant to reach a bridge can be seen to do so. */
function addDeckJoins(g: Geometry): void {
  for (const n of g.nodes ?? []) {
    for (const [key, how] of [["meets", "meets"], ["under", "under"]] as const) {
      const ref = (n as any)[key]?.deck;
      if (!ref) continue;
      const deck = S.geometry.find((d) => d.type === "deck" && (d.id === ref || d.name === ref));
      const ring = deck?.outline;
      if (!ring || ring.length < 2) { outlineSrc.addFeature(new Feature({ geometry: new Point([n.x, n.y]), lid: g.id, deckjoin: "missing", label: `no deck "${ref}"` })); continue; }
      let best: number[] = ring[0], bd = Infinity;
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i], b = ring[(i + 1) % ring.length];
        const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy;
        const t = L > 0 ? Math.max(0, Math.min(1, ((n.x - a[0]) * dx + (n.y - a[1]) * dy) / L)) : 0;
        const q = [a[0] + t * dx, a[1] + t * dy], d2 = (q[0] - n.x) ** 2 + (q[1] - n.y) ** 2;
        if (d2 < bd) { bd = d2; best = q; }
      }
      outlineSrc.addFeature(new Feature({ geometry: new LineString([[n.x, n.y], best]), lid: g.id, deckjoin: how, label: how === "meets" ? "meets deck" : "under deck" }));
    }
  }
}

/** The top height of a slab deck, written at each of its outline points, so the slope of a sloped deck can be read off the map. */
function deckVertexLabel(g: Geometry, k: number, h: number): void {
  outlineSrc.addFeature(new Feature({ geometry: new Point(g.outline[k]), lid: g.id, deckvtx: true, label: `${Math.round(h * 10) / 10} m` }));
}

let ctrlFeature: Feature<Polygon> | null = null;
export let midHandles: Coordinate[] = [];
let ctrlCollection = new Collection<Feature>();

/** The point half way (by length) along edge i's run of the resolved outline: the middle of the line for a polygon, of the curve for a spline. */
function runMidpoint(g: Geometry, i: number): XY | null {
  const pts: XY[] = [];
  g.outline.forEach((p, k) => {
    if (g.outline_edge_ids[k] === i) {
      if (!pts.length) pts.push(p);
      pts.push(g.outline[k + 1] ?? g.outline[0]);
    }
  });
  if (pts.length < 2) return null;
  const lens = pts.slice(1).map((p, k) => Math.hypot(p[0] - pts[k][0], p[1] - pts[k][1]));
  let half = lens.reduce((a, b) => a + b, 0) / 2;
  for (let k = 0; k < lens.length; k++) {
    if (half <= lens[k] || k === lens.length - 1) {
      const t = lens[k] > 0 ? Math.min(half / lens[k], 1) : 0;
      return [pts[k][0] + t * (pts[k + 1][0] - pts[k][0]), pts[k][1] + t * (pts[k + 1][1] - pts[k][1])];
    }
    half -= lens[k];
  }
  return null;
}

export function syncSelection(): void {
  controlSrc.clear();
  edgeLabelSrc.clear();
  edgeHiSrc.clear();
  snapSrc.clear();
  ctrlFeature = null;
  midHandles = [];
  ctrlCollection.clear();
  const g = geomOf(S.selected);
  // snap targets: every OTHER layer's outline and control vertices
  for (const o of S.geometry) {
    if (!o.visible || o.id === S.selected) continue;
    const p = polygonOf(o);
    if (p) snapSrc.addFeature(new Feature(p));
    if (o.control) snapSrc.addFeature(new Feature(new MultiPoint(o.control)));
    if (o.type === "partition") {
      for (const ln of o.lines ?? []) if (ln.points.length > 1) snapSrc.addFeature(new Feature(new LineString(ln.points)));
    }
    if (o.type === "network") {
      for (const pl of o.polylines ?? []) if (pl.points.length > 1) snapSrc.addFeature(new Feature(new LineString(pl.points)));
      if (o.nodes?.length) snapSrc.addFeature(new Feature(new MultiPoint(o.nodes.map((n) => [n.x, n.y]))));
    }
  }
  handleSrc.clear();
  handleCollection.clear();
  if (g && g.visible && !g.locked) addHandles(g);
  for (const q of selectedVertexPoints()) handleSrc.addFeature(new Feature({ geometry: new Point(q), role: "vsel" })); // v5 2.3: shift-clicked vertices
  if (g && g.visible && g.control && g.welds) g.control.forEach((q, i) => g.welds![i] && handleSrc.addFeature(new Feature({ geometry: new Point(q), role: "weld" })));
  if (!g || !g.visible) return;
  if (g.control && g.control.length >= 3) {
    const f = new Feature({ geometry: new Polygon([[...g.control, g.control[0]]]), kind: g.kind, locked: g.locked, lid: g.id });
    controlSrc.addFeature(f);
    ctrlFeature = f as Feature<Polygon>;
    if (!g.locked) ctrlCollection.push(f);
    g.control.forEach((p, i) => {
      const q = g.control![(i + 1) % g.control!.length];
      // label at the middle of that edge's OUTLINE run (so it sits on the curve for a spline)
      const mid = runMidpoint(g, i) ?? ([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2] as XY);
      midHandles.push(mid);
      edgeLabelSrc.addFeature(new Feature({ geometry: new Point(mid), edge: i }));
    });
  }
  for (const e of S.selectedEdges) {
    const pts: XY[] = [];
    g.outline.forEach((p, k) => {
      if (g.outline_edge_ids[k] === e) {
        if (!pts.length && k > 0) pts.push(g.outline[k]);
        pts.push(g.outline[k + 1] ?? g.outline[0]);
      }
    });
    if (pts.length > 1) edgeHiSrc.addFeature(new Feature(new LineString(pts)));
  }
}

/** Handles for layers that are not polygons: a hill's centre and radius, a network's nodes and link midpoints. */
function addHandles(g: Geometry): void {
  const add = (f: Feature) => {
    handleSrc.addFeature(f);
    handleCollection.push(f);
  };
  if (g.type === "hill" && g.center) {
    const a = g.semi_major_m ?? g.radius_m ?? 0;
    const ax = g.axis ?? [0, 1];
    add(new Feature({ geometry: new Point(g.center), role: "center", lid: g.id }));
    add(new Feature({ geometry: new Point([g.center[0] + ax[0] * a, g.center[1] + ax[1] * a]), role: "radius", lid: g.id }));
  } else if (g.type === "ridge") {
    for (const n of (g.nodes ?? []) as RidgeNode[]) {
      const fp = footPoints(g, n);
      const leaning = Math.hypot(fp.centre[0] - n.x, fp.centre[1] - n.y) > 1;
      if (leaning || n.id === S.selectedNode) add(new Feature({ geometry: new Point(fp.centre), role: "rbot", lid: g.id, nid: n.id }));
      if (n.id === S.selectedNode) add(new Feature({ geometry: new Point(fp.ring), role: "rwidth", lid: g.id, nid: n.id }));
      add(new Feature({ geometry: new Point([n.x, n.y]), role: "rtop", lid: g.id, nid: n.id }));
    }
    const byId = new Map(((g.nodes ?? []) as RidgeNode[]).map((n) => [n.id, n] as const));
    for (const lk of (g.links ?? []) as [string, string][]) {
      const a = byId.get(lk[0]);
      const b = byId.get(lk[1]);
      if (a && b) add(new Feature({ geometry: new Point([(a.x + b.x) / 2, (a.y + b.y) / 2]), role: "rmid", lid: g.id, link: lk }));
    }
  } else if (g.type === "line") {
    const byId = new Map(((g.nodes ?? []) as RidgeNode[]).map((n) => [n.id, n] as const));
    for (const n of (g.nodes ?? []) as RidgeNode[]) add(new Feature({ geometry: new Point([n.x, n.y]), role: "ltop", lid: g.id, nid: n.id }));
    for (const lk of (g.links ?? []) as [string, string][]) {
      const a = byId.get(lk[0]);
      const b = byId.get(lk[1]);
      if (a && b) add(new Feature({ geometry: new Point([(a.x + b.x) / 2, (a.y + b.y) / 2]), role: "lmid", lid: g.id, link: lk }));
    }
  } else if (g.type === "dunes") {
    const byId = new Map(((g.nodes ?? []) as RidgeNode[]).map((n) => [n.id, n] as const));
    for (const n of (g.nodes ?? []) as RidgeNode[]) add(new Feature({ geometry: new Point([n.x, n.y]), role: "dtop", lid: g.id, nid: n.id, gen: !!(n as any).generated }));
    for (const lk of (g.links ?? []) as [string, string][]) {
      const a = byId.get(lk[0]);
      const b = byId.get(lk[1]);
      if (a && b) add(new Feature({ geometry: new Point([(a.x + b.x) / 2, (a.y + b.y) / 2]), role: "dmid", lid: g.id, link: lk }));
    }
  } else if (g.type === "spots") {
    for (const p of g.points ?? []) add(new Feature({ geometry: new Point([p.x, p.y]), role: "spot", lid: g.id, sid: p.id }));
  } else if (g.type === "partition") {
    for (const ln of g.lines ?? []) {
      ln.points.forEach((q, i) => {
        add(new Feature({ geometry: new Point(q), role: "pvert", lid: g.id, line: ln.id, idx: i }));
        if (i > 0) add(new Feature({ geometry: new Point([(q[0] + ln.points[i - 1][0]) / 2, (q[1] + ln.points[i - 1][1]) / 2]), role: "pmid", lid: g.id, line: ln.id, idx: i }));
      });
    }
  } else if (g.type === "network") {
    for (const pl of g.polylines ?? []) {
      if (pl.points.length < 2) continue;
      const mid = new LineString(pl.points).getCoordinateAt(0.5);
      add(new Feature({ geometry: new Point(mid), role: "mid", lid: g.id, link: pl.link }));
    }
    for (const n of g.nodes ?? []) add(new Feature({ geometry: new Point([n.x, n.y]), role: "node", lid: g.id, nid: n.id }));
  }
}

function syncWarnings(): void {
  markSrc.getFeatures().filter((f) => f.get("warn")).forEach((f) => markSrc.removeFeature(f));
  for (const w of S.warnings) markSrc.addFeature(new Feature({ geometry: new Point([w.x_m, w.y_m]), warn: w.code, message: w.message }));
}

let flashTimer = 0;
function outlineLayerChanged(): void {
  const live = [...S.flash.values()].some((t) => performance.now() - t < 1400);
  if (live && !flashTimer) {
    const tick = () => {
      outlineSrc.changed();
      if ([...S.flash.values()].some((t) => performance.now() - t < 1400)) flashTimer = requestAnimationFrame(tick);
      else flashTimer = 0;
    };
    flashTimer = requestAnimationFrame(tick);
  }
}

export function flashLayer(id: string): void {
  S.flash.set(id, performance.now());
  changed("flash");
}

// ----------------------------------------------------------------------------- interactions

let drawI: Draw | null = null;
let modifyI: Modify | null = null;
let translateI: Translate | null = null;
let handleI: Translate | null = null;
let snapI: Snap | null = null;
let boxI: DragBox | null = null;
export const measureSrc = markSrc;

function updateSnapTolerance(): void {
  if (!snapI || !map) return;
  const res = map.getView().getResolution() ?? 1;
  const px = Math.min(Math.max(S.snapMetres / res, 3), 30);
  // Snap has no setter for its tolerance: rebuild it when it changes by more than a pixel
  const prev = (snapI as any).__px ?? 0;
  if (Math.abs(prev - px) > 1.5) updateSnapState();
}

function updateSnapState(): void {
  if (!map) return;
  if (snapI) map.removeInteraction(snapI);
  snapI = null;
  if (!S.snap || isMarkupTool(S.tool)) return; // v6 B14: markup never snaps
  const res = map.getView().getResolution() ?? 1;
  const px = Math.min(Math.max(S.snapMetres / res, 3), 30);
  snapI = new Snap({ source: snapSrc, pixelTolerance: px, vertex: true, edge: true });
  (snapI as any).__px = px;
  map.addInteraction(snapI); // Snap must be added last to get priority
}

function removeEditInteractions(): void {
  if (!map) return;
  for (const i of [drawI, modifyI, translateI, handleI, snapI, boxI]) if (i) map.removeInteraction(i);
  drawI = modifyI = translateI = handleI = snapI = boxI = null;
}

/** Whether a drag that starts here would grab a handle, a vertex or a selected shape (then the tools take it, not the selection box). */
function onEditable(e: MapBrowserEvent<any>): boolean {
  if (!map) return false;
  return map.hasFeatureAtPixel(e.pixel, { hitTolerance: 8, layerFilter: (l) => l === handleLayer || (l as VectorLayer<any>).getSource?.() === controlSrc });
}

function setupInteractions(): void {
  if (!map) return;
  removeEditInteractions();
  const tool = S.tool;
  if (tool === "select") {
    translateI = new Translate({ features: ctrlCollection, hitTolerance: 2, condition: primaryAction });
    translateI.on("translateend", onTranslateEnd);
    modifyI = new Modify({ source: controlSrc, pixelTolerance: 10, deleteCondition: never, insertVertexCondition: () => true });
    modifyI.on("modifystart", (e: any) => { modifyDown = e.mapBrowserEvent?.pixel ?? null; });
    modifyI.on("modifyend", onModifyEnd);
    handleI = new Translate({ layers: [handleLayer], hitTolerance: 6, condition: primaryAction });
    handleI.on("translateend", onHandleEnd);
    map.addInteraction(handleI);
    map.addInteraction(translateI);
    map.addInteraction(modifyI);
    // v8 A3: a left-drag that starts on empty map draws a selection box (it does not pan: the right button pans)
    boxI = new DragBox({ condition: (e) => S.tool === "select" && (e.originalEvent as MouseEvent).button === 0 && !(e.originalEvent as MouseEvent).altKey && !onEditable(e), className: "selbox" });
    boxI.on("boxend", () => {
      const ex = boxI!.getGeometry().getExtent();
      selectVerticesIn([ex[0], ex[1], ex[2], ex[3]], !!(boxI as any).__shift);
    });
    boxI.on("boxstart", (e: any) => { (boxI as any).__shift = !!e.mapBrowserEvent?.originalEvent?.shiftKey; });
    map.addInteraction(boxI);
  } else if (isMarkupTool(tool)) {
    drawI = markupDraw(tool, drawSrc, simplify, () => map!.getView().getResolution() ?? 1);
    map.addInteraction(drawI);
  } else if (tool === "lock") {
    drawI = new Draw({ source: drawSrc, type: "Polygon" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onLockEnd);
    map.addInteraction(drawI);
  } else if (tool === "valley" || tool === "cliff") {
    drawI = new Draw({ source: drawSrc, type: "LineString" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onLineEnd);
    map.addInteraction(drawI);
  } else if (tool === "dunecrest") {
    drawI = new Draw({ source: drawSrc, type: "LineString" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onDuneCrestEnd);
    map.addInteraction(drawI);
  } else if (tool === "ridge") {
    drawI = new Draw({ source: drawSrc, type: "LineString" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onRidgeEnd);
    map.addInteraction(drawI);
  } else if (tool === "spot") {
    drawI = new Draw({ source: drawSrc, type: "Point" });
    drawI.on("drawend", onSpotEnd);
    map.addInteraction(drawI);
  } else if (tool === "partition") {
    drawI = new Draw({ source: drawSrc, type: "LineString" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onPartitionEnd);
    map.addInteraction(drawI);
  } else if (tool === "hill") {
    drawI = new Draw({ source: drawSrc, type: "Point" });
    drawI.on("drawend", onHillEnd);
    map.addInteraction(drawI);
  } else if (tool === "river" || tool === "path" || tool === "canyon" || tool === "brush") {
    drawI = new Draw({ source: drawSrc, type: "LineString", freehand: tool === "brush" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", tool === "brush" ? onBrushEnd : onNetworkEnd);
    map.addInteraction(drawI);
  } else if (tool === "measure") {
    drawI = new Draw({ source: drawSrc, type: "LineString", maxPoints: 2 });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", onMeasureEnd);
    map.addInteraction(drawI);
  } else {
    drawI = new Draw({ source: drawSrc, type: "Polygon", freehand: tool === "freehand" });
    drawI.on("drawstart", () => drawSrc.clear());
    drawI.on("drawend", tool === "paint" ? onPaintEnd : tool === "dunes" ? onDunesEnd : tool === "relief" ? onReliefEnd : tool === "deck" ? onDeckEnd : onDrawEnd);
    map.addInteraction(drawI);
  }
  updateSnapState();
  map.getTargetElement().style.cursor = tool === "select" ? "" : "crosshair";
}

export function cancelDrawing(): void {
  drawI?.abortDrawing();
  drawSrc.clear();
}

function ringOf(f: Feature<Polygon>): XY[] {
  const ring = f.getGeometry()!.getCoordinates()[0];
  return ring.slice(0, -1).map((c) => [c[0], c[1]] as XY);
}

function near(a: XY, b: XY, tol = 1e-6): boolean {
  return Math.abs(a[0] - b[0]) < tol && Math.abs(a[1] - b[1]) < tol;
}

/** Turn what the user did with the handles into the matching engine call, so the history reads "moved point 3" or "inserted a point". */
let modifyDown: number[] | null = null;

async function onModifyEnd(evt: any): Promise<void> {
  const g = geomOf(S.selected);
  if (!g || !g.control || !ctrlFeature) return;
  const old = g.control;
  const now = ringOf(ctrlFeature);
  const up = evt.mapBrowserEvent?.pixel as number[] | undefined;
  if (modifyDown && up && Math.hypot(up[0] - modifyDown[0], up[1] - modifyDown[1]) < 4) {
    // a click, not a drag: OpenLayers has already inserted a vertex under the pointer; take it back (the click then selects the edge)
    syncSelection();
    return;
  }
  try {
    if (now.length === old.length) {
      const moved = now.map((p, i) => (near(p, old[i]) ? -1 : i)).filter((i) => i >= 0);
      if (moved.length === 1) await call("update_item", { layer: g.id, path: `vertices[${moved[0]}].position`, value: [now[moved[0]][0], now[moved[0]][1]], space: "m" });
      else if (moved.length > 1) await call("update_layer", { layer: g.id, changes: { shape_points: now, shape_space: "m" } });
    } else if (now.length === old.length + 1) {
      let k = -1;
      for (let i = 0; i < now.length; i++) {
        const without = now.filter((_, j) => j !== i);
        if (without.every((p, j) => near(p, old[j], 1e-3))) {
          k = i;
          break;
        }
      }
      if (k < 0) await call("update_layer", { layer: g.id, changes: { shape_points: now, shape_space: "m" } });
      else await call("add_item", { layer: g.id, list_name: "vertices", item: { after: (k - 1 + old.length) % old.length, x: now[k][0], y: now[k][1], space: "m" } });
    } else if (now.length === old.length - 1) {
      let k = -1;
      for (let i = 0; i < old.length; i++) {
        const without = old.filter((_, j) => j !== i);
        if (without.every((p, j) => near(p, now[j], 1e-3))) {
          k = i;
          break;
        }
      }
      if (k < 0) await call("update_layer", { layer: g.id, changes: { shape_points: now, shape_space: "m" } });
      else await call("remove_item", { layer: g.id, path: `vertices[${k}]` });
    }
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
  }
}

async function onTranslateEnd(evt: any): Promise<void> {
  const g = geomOf(S.selected);
  if (!g || !g.control) return;
  const dx = evt.coordinate[0] - evt.startCoordinate[0];
  const dy = evt.coordinate[1] - evt.startCoordinate[1];
  if (Math.hypot(dx, dy) < 1e-6) return;
  const pts = g.control.map((p) => [p[0] + dx, p[1] + dy]);
  const holes = (g.holes ?? []).map((hole) => hole.map((p) => [p[0] + dx, p[1] + dy])); // holes travel with the shape (else the edge numbers, vertex ids and merges would be reset)
  try {
    await call("update_layer", { layer: g.id, changes: { shape_points: pts, shape_holes: holes, shape_space: "m" }, reason: "dragged the whole shape" });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
  }
}

export function simplify(pts: XY[], tol: number): XY[] {
  // Ramer-Douglas-Peucker on an open polyline; the ring is closed by the caller
  if (pts.length < 3) return pts;
  const [a, b] = [pts[0], pts[pts.length - 1]];
  let dmax = 0;
  let idx = 0;
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy) || 1e-9;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.abs(dy * pts[i][0] - dx * pts[i][1] + b[0] * a[1] - b[1] * a[0]) / len;
    if (d > dmax) {
      dmax = d;
      idx = i;
    }
  }
  if (dmax <= tol) return [a, b];
  return [...simplify(pts.slice(0, idx + 1), tol).slice(0, -1), ...simplify(pts.slice(idx), tol)];
}

async function onDrawEnd(evt: any): Promise<void> {
  const ring = (evt.feature.getGeometry() as Polygon).getCoordinates()[0];
  let pts: XY[] = ring.slice(0, -1).map((c: Coordinate) => [c[0], c[1]] as XY);
  const tool = S.tool;
  window.setTimeout(() => drawSrc.clear(), 0);
  if (tool === "freehand") {
    const res = map!.getView().getResolution() ?? 1;
    pts = simplify([...pts, pts[0]], res * 6).slice(0, -1);
  }
  if (pts.length < 3) {
    toast("a shape needs at least 3 points", "error");
    return;
  }
  const isIsland = tool === "island";
  const names = new Set(S.project!.layers.map((l) => l.name));
  let n = S.project!.layers.filter((l) => l.type === "zone").length + 1;
  let name = isIsland ? "Island" : `Zone ${n}`;
  while (names.has(name)) name = `Zone ${++n}`;
  S.tool = "select";
  changed("tool");
  try {
    const r = await call<{ layer_id: string }>("add_layer", { type: isIsland ? "island" : "zone", name, points: pts, space: "m", shape_kind: tool === "zone" ? "polygon" : "spline", reason: `drew ${name}` });
    await refresh();
    S.selected = r.layer_id;
    S.selectedEdges = [];
    changed("selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}

// ----------------------------------------------------------------------------- change outline
let changeLayer: ImageLayer<ImageStatic> | null = null;

/** Draw the outline of the area the last edit changed, hold it for about a second, then fade it out. */
export async function showChangeOutline(blobUrl: string, extent: number[]): Promise<void> {
  if (!map) return;
  const layer = await makeImageLayer(blobUrl, extent, 19);
  if (!map) return;
  if (changeLayer) map.removeLayer(changeLayer);
  changeLayer = layer;
  layer.setOpacity(1);
  map.addLayer(layer);
  const t0 = performance.now();
  const step = () => {
    if (changeLayer !== layer) return;
    const k = (performance.now() - t0 - 1200) / 800;
    if (k >= 1) {
      map?.removeLayer(layer);
      changeLayer = null;
      return;
    }
    layer.setOpacity(Math.max(0, 1 - Math.max(k, 0)));
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/** The deck joins now on the map ("meets", "under" or "missing"), for the tests. */
export function deckJoins(): string[] {
  return outlineSrc.getFeatures().filter((f) => f.get("deckjoin")).map((f) => f.get("deckjoin") as string);
}
