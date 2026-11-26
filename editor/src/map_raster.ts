// The background pictures of the map: the base raster and the detail raster (split out of map.ts).
import ImageLayer from "ol/layer/Image";
import ImageStatic from "ol/source/ImageStatic";
import { debounce } from "./dom";
import { retrying } from "./loadstate";
import { S, changed, extentM } from "./store";
import { map, proj } from "./map";
import { DETAIL_SPAN_M } from "./detail_view";

/** The chip in the bottom-left corner of the 2D view: the cell size the picture is made from, and the "Detail" switch (v8 D3: zoomed in to under about 500 m, show that window from a finer grid). It is only 17 px high and sits on the edge so it never covers a click on the map. */
function cellBadge2d(mapCell: number | null, fineCell: number | null, kind: "" | "loading" | "error"): void {
  const host = document.getElementById("map");
  if (!host) return;
  let el = document.getElementById("cell2d");
  if (!el) {
    el = document.createElement("div");
    el.id = "cell2d";
    el.className = "cellbadge chip";
    el.dataset.k = "cellbadge2d";
    const txt = document.createElement("span");
    txt.className = "celltext";
    const lab = document.createElement("label");
    lab.title = "when zoomed in to under about 500 m, show that window from a finer grid (hillshade at about 1 m cells; the first time on a big map can take a while)";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.id = "detail2d";
    box.checked = S.detail2d;
    box.addEventListener("change", () => {
      S.detail2d = box.checked;
      changed("detail");
    });
    lab.append(box, " Detail");
    el.append(txt, lab);
    host.append(el);
  }
  const fmt = (v: number) => (v >= 10 ? v.toFixed(0) : v.toFixed(1));
  const text = kind === "loading" ? `loading ${fineCell === null ? "" : `${fmt(fineCell)} m `}detail…` : fineCell !== null ? `detail: ${fmt(fineCell)} m cells` : kind === "error" ? "detail not available" : mapCell !== null ? `ground: ${fmt(mapCell)} m cells` : "";
  (el.querySelector(".celltext") as HTMLElement).textContent = text;
  (el.querySelector("#detail2d") as HTMLInputElement).checked = S.detail2d;
  el.dataset.cell = String(fineCell ?? mapCell ?? "");
  el.dataset.text = text;
}

export let baseLayer: ImageLayer<ImageStatic> | null = null;
export let detailLayer: ImageLayer<ImageStatic> | null = null;
export let rasterToken = 0;
export let debugRaster = false;

export function setDebugRaster(on: boolean): void {
  debugRaster = on;
  loadBaseRaster(true);
}

// ----------------------------------------------------------------------------- raster

export function rasterUrl(size: number, region?: number[], cell?: number): string {
  const q = new URLSearchParams({ view: S.view, size: String(size), v: String(S.version) });
  if (debugRaster) q.set("debug", "1");
  if (S.final) q.set("final", "1");
  if (region) {
    q.set("x0", String(region[0]));
    q.set("y0", String(region[1]));
    q.set("x1", String(region[2]));
    q.set("y1", String(region[3]));
  }
  if (cell) q.set("cell", String(cell));
  return `/api/raster?${q}`;
}

export async function fetchRaster(url: string, signal?: AbortSignal): Promise<{ blobUrl: string; extent: number[]; cell: number | null } | null> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`the picture: engine answered ${r.status}`);
  const extent = JSON.parse(r.headers.get("X-Image-Extent") ?? "null");
  if (!extent) throw new Error("the picture came without its extent");
  const blobUrl = URL.createObjectURL(await r.blob());
  try {
    const img = new Image(); // v8 A2: decode it first, so a layer is only added once there is a picture to show
    img.src = blobUrl;
    await img.decode();
  } catch (e) {
    URL.revokeObjectURL(blobUrl);
    throw new Error(`the picture could not be decoded (${(e as Error).message})`);
  }
  return { blobUrl, extent, cell: Number(r.headers.get("X-Cell-M")) || null };
}

const LAYER_WAIT_MS = 3000; // OL loads a layer's picture only once the layer is rendered; a pane with no size yet never renders it, so do not wait for that

export function makeImageLayer(blobUrl: string, extent: number[], z: number): Promise<ImageLayer<ImageStatic>> {
  return new Promise((resolve) => {
    const src = new ImageStatic({ url: blobUrl, imageExtent: extent, projection: proj! });
    const layer = new ImageLayer({ source: src, zIndex: z, opacity: 0 });
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 3000); // the decoded picture is held by the layer; free the blob
      resolve(layer);
    };
    src.once("imageloadend", done);
    src.once("imageloaderror", done);
    window.setTimeout(done, LAYER_WAIT_MS);
    // attach it fully transparent and reveal it when the picture has loaded: the old picture stays until then, no flicker
    map!.addLayer(layer);
  });
}

let baseCtl: AbortController | null = null;
let baseBusy = 0;
let baseWaiters: (() => void)[] = [];

/** Resolves when no base picture is being fetched (or after `maxMs`): the 3D view waits for it so the 2D background comes first (v8 A2). */
export function baseRasterSettled(maxMs: number): Promise<void> {
  if (baseBusy === 0) return Promise.resolve();
  return new Promise((resolve) => {
    const t = window.setTimeout(resolve, maxMs);
    baseWaiters.push(() => {
      window.clearTimeout(t);
      resolve();
    });
  });
}

export async function loadBaseRaster(force = false, size = 1024): Promise<void> {
  if (!map || !proj) return;
  const token = ++rasterToken;
  baseCtl?.abort(new DOMException("superseded", "AbortError")); // v8 A2: a newer request makes the old one pointless
  const ver = S.version;
  const url = rasterUrl(size);
  baseBusy += 1;
  const got = await retrying("2d", "the map picture", (signal) => fetchRaster(url, signal), () => (token === rasterToken || force) && ver === S.version, (c) => (baseCtl = c)).finally(() => {
    baseBusy -= 1;
    if (baseBusy === 0) {
      const w = baseWaiters;
      baseWaiters = [];
      w.forEach((f) => f());
    }
  });
  if (!got || (token !== rasterToken && !force)) return;
  const layer = await makeImageLayer(got.blobUrl, got.extent, 0);
  if (token !== rasterToken) {
    map.removeLayer(layer);
    return;
  }
  layer.setOpacity(1);
  const old = baseLayer;
  baseLayer = layer;
  if (old) map.removeLayer(old);
  scheduleDetail();
}

export const scheduleRaster = debounce(() => {
  // progressive: a quick small picture first, then the full one if nothing else happened meanwhile
  const token = rasterToken + 1;
  loadBaseRaster(false, 512).then(() => {
    if (token === rasterToken) window.setTimeout(() => token === rasterToken && loadBaseRaster(false, 1024), 120);
  });
}, 60);

let detailCtl: AbortController | null = null;

export const scheduleDetail = debounce(async () => {
  if (!map || !proj) return;
  const ext = extentM();
  const size = map.getSize();
  if (!size || size[0] < 50 || size[1] < 50) return; // the map pane is hidden (3D only)
  const e = map.getView().calculateExtent(size);
  const w = e[2] - e[0];
  if (w > ext * 0.6) {
    cellBadge2d(S.project?.world.metres_per_pixel ?? null, null, "");
    if (detailLayer) {
      map.removeLayer(detailLayer);
      detailLayer = null;
    }
    return;
  }
  const region = [Math.max(0, e[0]), Math.max(0, e[1]), Math.min(ext, e[2]), Math.min(ext, e[3])];
  const ver = S.version;
  const mapCell = S.project?.world.metres_per_pixel ?? ext / 512;
  const fine = S.detail2d && !S.final && w < DETAIL_SPAN_M ? Math.max(1, w / 1400, ext / 8192) : 0; // v8 D3: the "Detail" toggle: this window from a finer grid
  const cell = fine && fine < mapCell * 0.99 ? Math.round(fine * 100) / 100 : undefined;
  cellBadge2d(cell ? null : mapCell, cell ? cell : null, cell ? "loading" : "");
  detailCtl?.abort(new DOMException("superseded", "AbortError"));
  const ctl = (detailCtl = new AbortController());
  const got = await fetchRaster(rasterUrl(1400, region, cell), ctl.signal).catch(() => null); // the detail picture is a bonus: no retry, no error badge
  if (!got || ver !== S.version || ctl !== detailCtl) {
    if (!got && cell && ctl === detailCtl) cellBadge2d(mapCell, null, "error");
    return;
  }
  cellBadge2d(cell ? null : mapCell, cell ? (got.cell ?? cell) : null, "");
  const layer = await makeImageLayer(got.blobUrl, got.extent, 1);
  layer.setOpacity(1);
  const old = detailLayer;
  detailLayer = layer;
  if (old) map!.removeLayer(old);
}, 250);


