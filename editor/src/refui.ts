import { Feature } from "ol";
import { Point } from "ol/geom";
import ImageLayer from "ol/layer/Image";
import VectorLayer from "ol/layer/Vector";
import ImageStatic from "ol/source/ImageStatic";
import VectorSource from "ol/source/Vector";
import { Circle as CircleStyle, Fill, Stroke, Style, Text } from "ol/style";
import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { clear, debounce, h, toast } from "./dom";
import { getMap, mapIntercept } from "./map";
import { refresh } from "./refresh";
import { S, changed, layerById, onChange } from "./store";
import type { Layer, XY } from "./types";

/**
 * Reference pictures (P5): the layer panel, the picker (the picture beside the map: click a spot in the picture, then the same spot on the
 * map), the picture draped on the 2D map, the compare dialog and the entry to the 3D photo-camera view. Everything the person does here is
 * one of the engine's tools (add_item pairs, align solve_camera, derive_shape from_picture ...): the same calls the agent has.
 */

const errMsg = (e: unknown) => (e instanceof ApiError ? e.message : String(e));

async function act<K extends ToolName>(tool: K, args: ToolArgs[K]): Promise<any | null> {
  try {
    return await call(tool, args);
  } catch (e) {
    toast(errMsg(e), "error", 9000);
    await refresh();
    return null;
  }
}

export function isReference(l: Layer | undefined | null): l is Layer {
  return !!l && l.type === "reference";
}

function activeRef(): Layer | undefined {
  const id = S.refPick?.id ?? S.selected;
  const l = layerById(id);
  return isReference(l) ? l : undefined;
}

// ----------------------------------------------------------------------------- upload

export async function uploadReference(file: File, layerId?: string): Promise<void> {
  try {
    const q = new URLSearchParams({ name: file.name });
    if (layerId) q.set("layer", layerId);
    const r = await fetch(`/api/reference/upload?${q}`, { method: "POST", body: file });
    const data = await r.json();
    if (!r.ok) throw new ApiError(data?.error ?? r.statusText, data?.kind);
    await refresh();
    S.selected = data.layer_id;
    changed("selection");
    toast(`added the picture ${file.name}: pick at least 4 spots that are the same in the picture and on the map`, "info", 6000);
  } catch (e) {
    toast(errMsg(e), "error", 9000);
  }
}

export function pickPictureFile(layerId?: string): void {
  const inp = h("input", { type: "file", accept: "image/*", style: { display: "none" }, "data-k": "refupload" });
  inp.addEventListener("change", () => {
    const f = inp.files?.[0];
    if (f) void uploadReference(f, layerId);
    inp.remove();
  });
  document.body.append(inp);
  inp.click();
}

// ----------------------------------------------------------------------------- 2D overlay + pair marks on the map

interface Overlay {
  layer: ImageLayer<ImageStatic>;
  key: string;
}
const overlays = new Map<string, Overlay>();
const loadToken = new Map<string, number>();
const pairSrc = new VectorSource();
let pairLayer: VectorLayer<VectorSource> | null = null;

function pairStyle(f: any): Style[] {
  const kind = f.get("kind") as string;
  if (kind === "line") return [new Style({ stroke: new Stroke({ color: "rgba(255,70,70,0.9)", width: 1.5 }) })];
  const col = kind === "pending" ? "#ffeb78" : f.get("enabled") ? "#3ddc84" : "#9a9a9a";
  return [
    new Style({
      image: new CircleStyle({ radius: 9, fill: new Fill({ color: "rgba(0,0,0,0.35)" }), stroke: new Stroke({ color: col, width: 2.5 }) }),
      text: new Text({ text: kind === "pending" ? "+" : String(f.get("n")), font: "bold 12px system-ui, sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "#000", width: 3 }) }),
    }),
  ];
}

function syncPairMarks(): void {
  const m = getMap();
  if (!m) return;
  if (!pairLayer) {
    pairLayer = new VectorLayer({ source: pairSrc, style: pairStyle as any, zIndex: 19, updateWhileInteracting: true });
    m.addLayer(pairLayer);
  }
  pairSrc.clear();
  const l = activeRef();
  if (!l) return;
  if (S.layout !== "ref" && S.selected !== l.id) return;
  (l.pairs as any[]).forEach((p, i) => pairSrc.addFeature(new Feature({ geometry: new Point(p.map), n: i + 1, enabled: p.enabled, kind: "pair" })));
  if (S.refPick?.map) pairSrc.addFeature(new Feature({ geometry: new Point(S.refPick.map), kind: "pending" }));
}

async function loadOverlay(l: Layer, key: string): Promise<void> {
  const m = getMap();
  if (!m) return;
  const tok = (loadToken.get(l.id) ?? 0) + 1;
  loadToken.set(l.id, tok);
  try {
    const r = await fetch(`/api/reference/${l.id}/warp.png?size=1024&v=${S.version}`);
    if (!r.ok || tok !== loadToken.get(l.id)) return;
    const extent = JSON.parse(r.headers.get("X-Image-Extent") ?? "null");
    if (!extent) return;
    const url = URL.createObjectURL(await r.blob());
    const src = new ImageStatic({ url, imageExtent: extent, projection: m.getView().getProjection() });
    const layer = new ImageLayer({ source: src, zIndex: 2, opacity: 0 });
    const done = () => {
      window.setTimeout(() => URL.revokeObjectURL(url), 3000);
      if (tok !== loadToken.get(l.id) || !overlays.has(l.id) && !wantOverlay(l.id)) {
        m.removeLayer(layer);
        return;
      }
      const cur = layerById(l.id);
      layer.setOpacity(cur ? (cur.opacity as number) : 0.6);
      const old = overlays.get(l.id);
      overlays.set(l.id, { layer, key });
      if (old) m.removeLayer(old.layer);
    };
    src.once("imageloadend", done);
    src.once("imageloaderror", () => {
      m.removeLayer(layer);
    });
    m.addLayer(layer);
  } catch {
    /* the overlay is a convenience; the panel shows the error when the person asks for it */
  }
}

function wantOverlay(id: string): boolean {
  const l = layerById(id);
  return !!l && isReference(l) && l.visible && !!l.solve && (l.opacity as number) > 0.001;
}

const syncOverlays = debounce(() => {
  const m = getMap();
  if (!m || !S.project) return;
  const want = S.project.layers.filter((l) => isReference(l) && wantOverlay(l.id));
  for (const [id, o] of [...overlays]) {
    if (!want.some((l) => l.id === id)) {
      m.removeLayer(o.layer);
      overlays.delete(id);
      loadToken.set(id, (loadToken.get(id) ?? 0) + 1);
    }
  }
  for (const l of want) {
    const ob = l.overlay_basis as { mode: string; terrain_hash?: string } | null | undefined;
    const key = `${l.id}|${ob?.mode === "frozen" ? ob.terrain_hash : S.version}`; //: a frozen overlay does not reload when the terrain changes
    const o = overlays.get(l.id);
    if (o && o.key === key) o.layer.setOpacity(l.opacity as number);
    else if (o) o.layer.setOpacity(l.opacity as number);
    if (!o || o.key !== key) void loadOverlay(l, key);
  }
}, 500);

/** For the tests: what the 2D overlay currently shows. */
export function overlayState(): { id: string; opacity: number; extent: number[] }[] {
  return [...overlays].map(([id, o]) => ({ id, opacity: o.layer.getOpacity(), extent: o.layer.getSource()!.getImageExtent() }));
}

// ----------------------------------------------------------------------------- the picker: picture beside the map

let paneBuilt = "";
let view = { s: 1, tx: 0, ty: 0 };
let stage: HTMLElement | null = null;
let marks: SVGSVGElement | null = null;
let statusEl: HTMLElement | null = null;
let preds: { img: XY; in_picture: boolean }[] | null = null;
let predKey = "";

const pane = () => document.getElementById("refpane")!;

export function startPicker(id: string): void {
  const l = layerById(id);
  if (!isReference(l) || !l.image) return toast("this reference has no picture yet", "error");
  S.refPick = { id, mode: "pair", img: null, map: null, measure: [], height: "", tolerance: 18, status: "click a spot in the picture, then the same spot on the map" };
  S.layout = "ref";
  S.matchRef = null;
  changed("layout", "refpick", "view3d");
}

export function leavePicker(): void {
  S.refPick = null;
  paneBuilt = "";
  mapIntercept.fn = null;
  if (S.layout === "ref") S.layout = "2d";
  changed("layout", "refpick");
}

function say(s: string): void {
  if (S.refPick) S.refPick.status = s;
  if (statusEl) statusEl.textContent = s;
}

function applyView(): void {
  if (stage) stage.style.transform = `translate(${view.tx}px, ${view.ty}px) scale(${view.s})`;
  drawMarks();
}

function fitPicture(): void {
  const l = activeRef();
  const box = pane().querySelector(".refview") as HTMLElement | null;
  if (!l?.image || !box) return;
  const bw = Math.max(box.clientWidth, 50);
  const bh = Math.max(box.clientHeight, 50);
  const s = Math.min(bw / l.image.width, bh / l.image.height) * 0.98;
  view = { s, tx: (bw - l.image.width * s) / 2, ty: (bh - l.image.height * s) / 2 };
  applyView();
}

function svgEl<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

function drawMarks(): void {
  if (!marks) return;
  const l = activeRef();
  while (marks.firstChild) marks.removeChild(marks.firstChild);
  if (!l) return;
  const k = 1 / view.s;
  const dot = (p: XY, col: string, label: string, r = 9) => {
    marks!.append(svgEl("circle", { cx: p[0], cy: p[1], r: r * k, fill: "rgba(0,0,0,0.3)", stroke: col, "stroke-width": 2.5 * k }));
    if (label) {
      const t = svgEl("text", { x: p[0] + (r + 3) * k, y: p[1] - r * k * 0.4, fill: "#fff", stroke: "#000", "stroke-width": 3 * k, "paint-order": "stroke", "font-size": 13 * k, "font-weight": 700 });
      t.textContent = label;
      marks!.append(t);
    }
  };
  (l.pairs as any[]).forEach((p, i) => {
    if (preds && preds[i]?.in_picture) {
      const q = preds[i].img;
      marks!.append(svgEl("line", { x1: p.img[0], y1: p.img[1], x2: q[0], y2: q[1], stroke: "rgba(255,70,70,0.95)", "stroke-width": 1.5 * k }));
      marks!.append(svgEl("path", { d: `M${q[0] - 5 * k},${q[1] - 5 * k} L${q[0] + 5 * k},${q[1] + 5 * k} M${q[0] + 5 * k},${q[1] - 5 * k} L${q[0] - 5 * k},${q[1] + 5 * k}`, stroke: "#ff4646", "stroke-width": 2 * k, fill: "none" }));
    }
    dot(p.img, p.enabled ? "#3ddc84" : "#9a9a9a", String(i + 1));
  });
  const pk = S.refPick;
  if (pk?.img) dot(pk.img, "#ffeb78", "+");
  if (pk && pk.measure.length) {
    pk.measure.forEach((p) => dot(p, "#4de3ff", "", 6));
    if (pk.measure.length === 2) marks.append(svgEl("line", { x1: pk.measure[0][0], y1: pk.measure[0][1], x2: pk.measure[1][0], y2: pk.measure[1][1], stroke: "#4de3ff", "stroke-width": 2 * k }));
  }
}

async function loadPredictions(): Promise<void> {
  const l = activeRef();
  if (!l || !l.solve || !l.pairs.length || S.layout !== "ref") {
    preds = null;
    return;
  }
  const key = `${l.id}|${S.version}`;
  if (key === predKey) return;
  predKey = key;
  try {
    const r = await call<any>("sample", { at: "map_to_picture", args: { layer: l.id, points: (l.pairs as any[]).map((p) => p.map), space: "m" } });
    preds = r.points;
  } catch {
    preds = null;
  }
  drawMarks();
}

async function commitPair(): Promise<void> {
  const pk = S.refPick;
  if (!pk || !pk.img || !pk.map) return;
  const item: Record<string, unknown> = { img: pk.img, at: pk.map, space: "m" };
  if (pk.height.trim() !== "" && Number.isFinite(Number(pk.height))) item.height_m = Number(pk.height);
  pk.img = null;
  pk.map = null;
  syncPairMarks();
  drawMarks();
  const r = await act("add_item", { layer: pk.id, list_name: "pairs", item, reason: "matched a spot in the reference picture to the map" });
  if (!r) return;
  say(r.solved ? `pair ${r.n} added: ${r.model}, mean error ${r.mean_error_px} px${r.hints?.length ? ` · ${r.hints[0]}` : ""}` : `pair ${r.n} added (${r.not_solved_because ?? "not solved yet"})`);
}

async function onPictureClick(x: number, y: number): Promise<void> {
  const pk = S.refPick;
  const l = activeRef();
  if (!pk || !l?.image) return;
  if (x < 0 || y < 0 || x > l.image.width || y > l.image.height) return;
  if (pk.mode === "pair") {
    pk.img = [x, y];
    say(pk.map ? "adding the pair…" : "now click the same spot on the map");
    drawMarks();
    if (pk.map) await commitPair();
  } else if (pk.mode === "outline") {
    if (!(l as any).rectified) {
      say("warping the picture onto the map first…");
      if (!(await act("generate", { kind: "rectify", layer: pk.id, args: {}, reason: "rectified the picture to outline it" }))) return;
    }
    say("outlining the region of that colour…");
    const r = await act("derive_shape", { op: "from_picture", args: { reference: pk.id, samples: [[x, y]], space: "img", tolerance: pk.tolerance, text: "outlined from the picture" } });
    if (r) {
      const p = r.proposals?.[0];
      say(p ? `proposed ${r.pieces} area(s), ${r.area_km2} km² in all (the largest has ${p.vertices} points) in "${r.markup_layer}": see the Markup tab. Nothing in the terrain changed.` : "nothing proposed");
    }
  } else {
    if (pk.measure.length >= 2) pk.measure = [];
    pk.measure.push([x, y]);
    drawMarks();
    if (pk.measure.length === 2) {
      const r = await act("sample", { at: "measure_reference", args: { layer: pk.id, shapes: [{ kind: "line", points: pk.measure, label: "measured" }] } });
      const s = r?.shapes?.[0];
      say(s?.error ? s.error : s ? `${s.length_m} m across (${s.along_ground_m} m along the ground), rise ${s.rise_m} m` : "could not measure");
    } else say("click the second end");
  }
}

function buildPane(): void {
  const l = activeRef();
  const el = pane();
  clear(el);
  if (!l?.image) return;
  const pk = S.refPick!;
  const modeBtn = (m: typeof pk.mode, label: string, title: string) =>
    h("button", { class: pk.mode === m ? "on" : "", title, "data-k": `refmode.${m}`, onclick: () => { pk.mode = m; pk.img = pk.map = null; pk.measure = []; say(m === "pair" ? "click a spot in the picture, then the same spot on the map" : m === "outline" ? "click inside a region of the picture to outline it (it becomes a proposal)" : "click two points in the picture"); buildPane(); syncPairMarks(); } }, label);
  statusEl = h("span", { class: "refstatus" }, pk.status);
  const head = h("div", { class: "refhead" },
    h("b", {}, l.name),
    modeBtn("pair", "Match points", "click a spot in the picture, then the same spot on the map"),
    modeBtn("outline", "Outline", "click a region in the picture: it is outlined and proposed as an area (never applied)"),
    modeBtn("measure", "Measure", "click two points in the picture to read the distance in metres"),
    pk.mode === "pair" ? h("label", { class: "reflbl", title: "the real height of the next spot (metres above sea); leave blank for the ground there" }, "height m", h("input", { type: "number", "data-k": "refheight", placeholder: "ground", value: pk.height, oninput: (e: Event) => { pk.height = (e.target as HTMLInputElement).value; } })) : null,
    pk.mode === "outline" ? h("label", { class: "reflbl", title: "colour distance: 10 tight, 25 loose" }, "tolerance", h("input", { type: "number", "data-k": "reftol", min: "4", max: "60", value: String(pk.tolerance), onchange: (e: Event) => { pk.tolerance = Number((e.target as HTMLInputElement).value) || 18; } })) : null,
    h("button", { title: "show the whole picture", onclick: fitPicture }, "Fit"),
    h("button", { class: "primary", "data-k": "refdone", onclick: leavePicker }, "Done"),
  );
  const box = h("div", { class: "refview" });
  const img = h("img", { src: `/api/reference/${l.id}/image?v=${l.image.sha1}`, draggable: false, width: l.image.width, height: l.image.height });
  marks = svgEl("svg", { width: l.image.width, height: l.image.height, viewBox: `0 0 ${l.image.width} ${l.image.height}` });
  marks.classList.add("refmarks");
  stage = h("div", { class: "refstage", style: { width: `${l.image.width}px`, height: `${l.image.height}px` } }, img, marks);
  box.append(stage);
  el.append(head, statusEl, box);
  // pan (drag), zoom (wheel), click
  let drag: { x: number; y: number; moved: number } | null = null;
  box.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, moved: 0 };
    box.setPointerCapture(e.pointerId);
  });
  box.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (drag.moved > 4) {
      view.tx += dx;
      view.ty += dy;
      applyView();
    }
  });
  box.addEventListener("pointerup", (e) => {
    const d = drag;
    drag = null;
    try {
      box.releasePointerCapture(e.pointerId);
    } catch {
      /* not captured */
    }
    if (!d || d.moved > 4) return;
    const r = box.getBoundingClientRect();
    void onPictureClick((e.clientX - r.left - view.tx) / view.s, (e.clientY - r.top - view.ty) / view.s);
  });
  box.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = box.getBoundingClientRect();
    const cx = e.clientX - r.left;
    const cy = e.clientY - r.top;
    const k = Math.exp(-e.deltaY * 0.0015);
    const s = Math.min(Math.max(view.s * k, 0.02), 40);
    view.tx = cx - ((cx - view.tx) / view.s) * s;
    view.ty = cy - ((cy - view.ty) / view.s) * s;
    view.s = s;
    applyView();
  }, { passive: false });
  window.setTimeout(fitPicture, 0);
}

function syncPane(): void {
  const on = S.layout === "ref" && !!S.refPick;
  pane().style.display = on ? "flex" : "none";
  if (!on) {
    mapIntercept.fn = null;
    if (S.refPick && S.layout !== "ref") {
      S.refPick = null;
      paneBuilt = "";
    }
    return;
  }
  const l = activeRef();
  if (!l?.image) return leavePicker();
  const key = `${l.id}|${l.image.sha1}|${S.refPick!.mode}`;
  if (paneBuilt !== key) {
    paneBuilt = key;
    buildPane();
  } else {
    drawMarks();
  }
  mapIntercept.fn = (c) => {
    const pk = S.refPick;
    if (!pk || pk.mode !== "pair" || S.tool !== "select") return false;
    pk.map = [c[0], c[1]];
    say(pk.img ? "adding the pair…" : "now click the same spot in the picture");
    syncPairMarks();
    if (pk.img) void commitPair();
    return true;
  };
}

// ----------------------------------------------------------------------------- compare dialog

export async function openCompare(l: Layer): Promise<void> {
  const box = document.getElementById("modal")!;
  clear(box);
  const sol = l.solve as any;
  const img = h("img", { class: "bigimg", alt: "comparison" });
  const stat = h("div", { class: "hint" }, "rendering…");
  const view = h("select", { "data-k": "cmpview" }, ...(sol?.camera ? ["3d", "hillshade", "surface"] : ["hillshade", "surface"]).map((o) => h("option", { value: o }, o === "3d" ? "terrain from the photo's camera" : `map: ${o}`)));
  const mode = h("select", { "data-k": "cmpmode" }, ...["side_by_side", "blend", "split", "difference"].map((o) => h("option", { value: o }, o.replace("_", " "))));
  let token = 0;
  const run = async () => {
    const t = ++token;
    stat.textContent = "rendering…";
    try {
      const r = await call<any>("render", { view: "compare", args: { layer: l.id, view: view.value, mode: mode.value, size: 1100 } });
      if (t !== token) return;
      img.src = `data:image/png;base64,${r.png_b64}`;
      stat.textContent = `${r.info.model} · ${r.info.image_size?.join(" × ") ?? ""}`;
    } catch (e) {
      stat.textContent = errMsg(e);
    }
  };
  view.addEventListener("change", run);
  mode.addEventListener("change", run);
  const close = () => {
    box.hidden = true;
    clear(box);
  };
  box.append(h("div", { class: "modalbox wide" }, h("h3", {}, `Compare: ${l.name}`), h("div", { class: "cmprow" }, view, mode, h("button", { onclick: close, "data-k": "cmpclose" }, "Close")), stat, img));
  box.hidden = false;
  await run();
}

// ----------------------------------------------------------------------------- 3D photo camera

export function showInPhotoCamera(l: Layer): void {
  if (!(l.solve as any)?.camera) return toast("this reference has no perspective camera: it needs 6 or more pairs (with a few real heights)", "error");
  S.matchRef = { id: l.id, blend: 0.5 };
  S.layout = "3d";
  changed("layout", "view3d");
}

// ----------------------------------------------------------------------------- the layer panel

const f1 = (v: number | null | undefined, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "" : String(Math.round(v * 10 ** d) / 10 ** d));

function pairTable(l: Layer): HTMLElement {
  const sol = l.solve as any;
  const ids: string[] = sol?.pair_ids ?? [];
  const tb = h("table", { class: "pairtab" });
  tb.append(h("tr", {}, h("th", {}, "#"), h("th", {}, "picture"), h("th", {}, "height m"), h("th", {}, "err px"), h("th", {}, "use"), h("th", {})));
  (l.pairs as any[]).forEach((p, i) => {
    const k = ids.indexOf(p.id);
    const err = k >= 0 ? sol.pair_errors_px[k] : null;
    const inl = k >= 0 ? sol.inliers[k] : true;
    tb.append(h("tr", { class: `${!p.enabled ? "off" : ""}${err !== null && !inl ? " bad" : ""}`, "data-pair": p.id },
      h("td", {}, String(i + 1)),
      h("td", { title: `map ${f1(p.map[0], 0)}, ${f1(p.map[1], 0)} m` }, `${f1(p.img[0], 0)}, ${f1(p.img[1], 0)}`),
      h("td", {}, h("input", { type: "number", "data-k": `pairh.${p.id}`, placeholder: "ground", value: p.height_m === null ? "" : String(p.height_m), onchange: (e: Event) => { const v = (e.target as HTMLInputElement).value; void act("update_item", { layer: l.id, path: `pairs[${p.id}]`, value: { height_m: v === "" ? null : Number(v) } }); } })),
      h("td", { class: "e" }, err === null ? "" : `${f1(err)}${inl ? "" : " ✗"}`),
      h("td", {}, h("input", { type: "checkbox", checked: p.enabled, "data-k": `paire.${p.id}`, onchange: (e: Event) => void act("update_item", { layer: l.id, path: `pairs[${p.id}]`, value: { enabled: (e.target as HTMLInputElement).checked } }) })),
      h("td", {}, h("button", { class: "ib", title: "delete this pair", onclick: () => void act("remove_item", { layer: l.id, path: `pairs[${p.id}]` }) }, "✕")),
    ));
  });
  return tb;
}

function report(l: Layer): HTMLElement {
  const sol = l.solve as any;
  const box = h("div", { class: "solvebox", "data-k": "solvebox" });
  if (!sol) {
    box.append(h("div", { class: "hint" }, `${(l.pairs as any[]).filter((p) => p.enabled).length} pair(s). A solve needs at least 4 (6 or more, with a few real heights, for a perspective camera).`));
    return box;
  }
  box.append(h("div", {}, h("b", {}, sol.model === "pinhole" ? "Camera solved" : "Top-down mapping solved"), ` · mean error ${sol.mean_error_px} px (${sol.error_percent_of_image}% of the picture), worst ${sol.max_error_px} px`));
  box.append(h("div", { class: "hint" }, sol.why));
  const c = sol.camera;
  if (c) {
    box.append(h("div", { class: "cam" }, `position x ${f1(c.position[0], 0)}, y ${f1(c.position[1], 0)}, z ${f1(c.position[2], 0)} m · looks toward ${f1(c.heading_deg)}° (compass), pitch ${f1(c.pitch_deg)}° down, roll ${f1(c.roll_deg)}° · field of view ${f1(c.fov_v_deg)}° tall`));
  }
  for (const hint of sol.hints ?? []) box.append(h("div", { class: "hint warn" }, hint));
  return box;
}

async function refreshOverlay(id: string): Promise<void> {
  try {
    const r = await call<{ needs_confirm?: boolean; stale_markup?: number; message?: string }>("align", { layer: id, op: "refresh_overlay" });
    if (r.needs_confirm) {
      if (!window.confirm(`${r.message ?? "Markup was drawn on the old overlay."}\n\nRefresh anyway?`)) return;
      await call("align", { layer: id, op: "refresh_overlay", args: { confirm: true } });
    }
    await refresh();
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}

export function referencePanel(l: Layer, common: HTMLElement): HTMLElement {
  const sol = l.solve as any;
  const targets = (S.project?.layers ?? []).filter((x) => ["island", "zone", "paint", "network"].includes(x.type));
  let snapTarget = targets.find((x) => x.type === "zone")?.id ?? targets[0]?.id ?? "";
  let snapM = 60;
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const op = h("input", { type: "range", min: "0", max: "1", step: "0.05", value: String(l.opacity), "data-k": "refopacity" });
  op.addEventListener("input", () => {
    const o = overlays.get(l.id);
    if (o) o.layer.setOpacity(Number(op.value));
  });
  op.addEventListener("change", () => void upd({ opacity: Number(op.value) }));
  const body = h("div", { class: "section" },
    h("div", { class: "stitle" }, "Reference picture"),
    l.image
      ? h("div", {}, h("img", { class: "refthumb", src: `/api/reference/${l.id}/image?v=${l.image.sha1}`, alt: l.name }), h("div", { class: "hint" }, `${l.image.width} × ${l.image.height} px · ${l.image.path}`))
      : h("div", { class: "hint" }, "no picture yet"),
    h("div", { class: "btnrow" },
      h("button", { "data-k": "refpick", class: "primary", disabled: !l.image, title: "put the picture beside the map and match spots in it to spots on the map", onclick: () => startPicker(l.id) }, "Match points…"),
      h("button", { "data-k": "refswap", title: "load another picture into this layer (keeps the pairs)", onclick: () => pickPictureFile(l.id) }, "Change picture"),
    ),
    h("div", { class: "row" }, h("label", {}, "overlay opacity"), op),
    sol ? h("div", { class: "row", title: "frozen: the picture stays put while you edit the terrain. live: it follows the terrain (use it to check whether the terrain now agrees with the picture)" },
      h("label", {}, "overlay"),
      h("select", { "data-k": "refbasis", onchange: (e: Event) => void act("update_layer", { layer: l.id, changes: { set_overlay_basis: (e.target as HTMLSelectElement).value }, reason: "changed the overlay basis" }) },
        ...[["frozen", "frozen (holds still)"], ["live", "live (follows the terrain)"]].map(([v, t]) => h("option", { value: v, selected: ((l.overlay_basis as any)?.mode ?? "live") === v }, t))),
      h("button", { "data-k": "refrefresh", title: "re-warp the overlay on the terrain as it is now", onclick: () => void refreshOverlay(l.id) }, "Refresh"),
      h("button", { "data-k": "refrectify", title: "warp the picture into map metres and keep it: it becomes the underlay (the opacity slider above) and shapes can be read from its colours", onclick: async () => { const r = await act("generate", { kind: "rectify", layer: l.id, args: {}, reason: "rectified the reference" }); if (r) toast(`rectified: error ${(r.error_at_pairs ?? r.error_at_matches)?.mean_m ?? "?"} m at the ${r.error_at_pairs ? "pairs" : "matches"}${r.warnings?.length ? ` · ${r.warnings[0]}` : ""}`, "info", 6000); } }, "Rectify")) : null,
    h("div", { class: "row" }, h("label", {}, "model"),
      h("select", { "data-k": "refmodel", onchange: (e: Event) => void act("align", { layer: l.id, op: "solve_camera", args: { model: (e.target as HTMLSelectElement).value }, reason: "solved the reference" }) },
        ...[["auto", "auto (the better fit)"], ["homography", "top-down (homography)"], ["pinhole", "perspective camera"]].map(([v, t]) => h("option", { value: v, selected: l.model === v }, t)))),
    h("div", { class: "btnrow" },
      h("button", { "data-k": "refsolve", disabled: (l.pairs as any[]).filter((p) => p.enabled).length < 4, onclick: async () => { const r = await act("align", { layer: l.id, op: "solve_camera", reason: "solved the reference" }); if (r) toast(`${r.model}: mean error ${r.mean_error_px} px`, "info", 3500); } }, "Solve"),
      h("button", { "data-k": "refcompare", disabled: !sol, onclick: () => void openCompare(l), title: "terrain beside the picture, from the picture's own camera" }, "Compare…"),
      h("button", { "data-k": "ref3d", disabled: !sol?.camera, title: "the 3D view locked to the photo's camera, picture blended over it", onclick: () => showInPhotoCamera(l) }, "3D from the photo"),
    ),
    report(l),
    (l.pairs as any[]).length ? pairTable(l) : h("div", { class: "hint" }, "No pairs yet: press Match points…"),
    (l.pairs as any[]).length ? h("div", { class: "btnrow" }, h("button", { onclick: () => void act("update_layer", { layer: l.id, changes: { clear_pairs: true } }) }, "Clear all pairs")) : null,
    sol ? h("div", { class: "stitle" }, "Follow the picture (proposals only)") : null,
    sol ? h("div", { class: "row" }, h("label", {}, "outline of"),
      h("select", { "data-k": "snaptarget", onchange: (e: Event) => { snapTarget = (e.target as HTMLSelectElement).value; } }, ...targets.map((t) => h("option", { value: t.id, selected: t.id === snapTarget }, t.name)))) : null,
    sol ? h("div", { class: "row" }, h("label", {}, "search within m"), h("input", { type: "number", "data-k": "snapm", value: "60", min: "5", max: "2000", onchange: (e: Event) => { snapM = Number((e.target as HTMLInputElement).value) || 60; } })) : null,
    sol ? h("div", { class: "btnrow" },
      h("button", { "data-k": "refsnap", disabled: !targets.length, title: "propose where that outline would move to follow the picture's edges (the layer itself is not changed)", onclick: async () => {
        const r = await act("generate", { kind: "reference_edge_snap", layer: l.id, args: { target: snapTarget, max_m: snapM } });
        if (r) toast(`proposal added to "${r.markup_layer}": largest move ${r.largest_shift_m} m, average ${r.mean_shift_m} m. Nothing changed yet.`, "info", 7000);
      } }, "Propose edge snap"),
    ) : null,
    h("div", { class: "hint" }, "A reference never changes the terrain. Outlines and snaps appear as proposals in the Markup tab for you to accept or dismiss."),
  );
  return h("div", {}, common, body);
}

// ----------------------------------------------------------------------------- wiring

export function initRefUI(): void {
  onChange((what) => {
    if (what.has("project") || what.has("layout") || what.has("refpick") || what.has("selection")) {
      syncPairMarks();
      syncPane();
      void loadPredictions();
    }
    if (what.has("project") || what.has("layout")) syncOverlays();
    if (what.has("layout")) window.setTimeout(() => getMap()?.updateSize(), 0);
  });
  (window as any).__igref = {
    overlays: overlayState,
    pairMarks: () => pairSrc.getFeatures().map((f) => ({ kind: f.get("kind"), n: f.get("n") })),
    pane: () => ({ open: S.layout === "ref" && !!S.refPick, mode: S.refPick?.mode, scale: view.s, tx: view.tx, ty: view.ty, marks: marks?.childElementCount ?? 0, status: S.refPick?.status ?? "" }),
    startPicker,
  };
}
