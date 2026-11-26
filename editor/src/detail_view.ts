// v8 D3: fine detail up close in the 3D view. When the visible ground spans under about 500 m, the engine is asked for that window on a finer grid and a patch is laid over the map-grid terrain;
// zooming out drops it again. A badge says the cell size in use. The pieces of view3d.ts it needs come in as arguments (view3d.ts imports this file, not the other way round).
import * as THREE from "three";
import { h } from "./dom";
import { S } from "./store";

export const DETAIL_SPAN_M = 500; // the visible ground under this asks for a finer window
const MAX_SIDE = 700; // cells along the window's side: three.js builds it in the browser
const FINEST_GRID = 8193;

export interface DetailEnv {
  scene: THREE.Scene;
  extent: number;
  sea: number;
  exag: number;
  surfaceMat: THREE.MeshStandardMaterial | null; // the map-grid terrain's material: the window is cut out of it
  waterMat: THREE.MeshStandardMaterial | null;
  fetchTexture: (size: number, signal: AbortSignal, region: number[], cell: number) => Promise<{ tex: THREE.Texture; extent: number[] }>;
  done: () => void; // something changed: draw again
}

interface Req {
  cx: number;
  cy: number;
  win: number;
  cell: number;
  version: number;
  colour: string;
}

let group: THREE.Group | null = null;
let current: Req | null = null;
let currentCell: number | null = null;
let ctl: AbortController | null = null;
let token = 0;
let badgeEl: HTMLElement | null = null;
let state: "map" | "loading" | "fine" | "error" = "map";

export function detailCell(): number | null {
  return currentCell;
}

/** The badge in the corner of the 3D view: which cell size the picture is made from. */
export function cellBadge(host: HTMLElement | null, mapCell: number): void {
  if (!host) return;
  if (!badgeEl) {
    badgeEl = h("div", { class: "cellbadge", "data-k": "cellbadge", title: "the size of one cell of the ground you are looking at; closer in, a finer grid is asked for (the 'fine detail' switch turns that off)" });
    host.append(badgeEl);
  }
  const fmt = (v: number) => (v >= 10 ? v.toFixed(0) : v.toFixed(1));
  badgeEl.textContent = state === "loading" ? `ground: ${fmt(mapCell)} m cells · loading ${fmt(current?.cell ?? 1)} m detail…` : state === "fine" && currentCell !== null ? `ground: ${fmt(currentCell)} m cells (detail)` : state === "error" ? `ground: ${fmt(mapCell)} m cells · detail not available` : `ground: ${fmt(mapCell)} m cells`;
  badgeEl.dataset.state = state;
  badgeEl.dataset.cell = String(state === "fine" && currentCell !== null ? currentCell : mapCell);
}

/** Take the window away and show the map-grid terrain whole again. */
export function clearDetail(env: Pick<DetailEnv, "scene" | "surfaceMat" | "waterMat">): void {
  ctl?.abort(new DOMException("superseded", "AbortError"));
  token++;
  if (group) {
    env.scene.remove(group);
    group.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      const mat = m.material as THREE.MeshStandardMaterial | undefined;
      mat?.map?.dispose();
      mat?.dispose();
    });
    group = null;
  }
  for (const m of [env.surfaceMat, env.waterMat]) if (m) { m.clippingPlanes = null; m.needsUpdate = true; }
  current = null;
  currentCell = null;
  state = "map";
}

/** What to ask for, given where the camera looks (map metres), the span of ground it sees and its elevation; null when the view is not close or the editing grid is already as fine. */
export function wanted(cx: number, cy: number, span: number, elevDeg: number, extent: number, mapCell: number): Req | null {
  if (span >= DETAIL_SPAN_M) return null;
  const s = Math.max(Math.sin((Math.min(Math.max(elevDeg, 5), 89.5) * Math.PI) / 180), 0.4);
  const win = Math.min(extent, Math.max(120, (span * 1.6) / s));
  const cell = Math.max(1, win / MAX_SIDE, extent / (FINEST_GRID - 1));
  if (cell >= mapCell * 0.99) return null;
  return { cx, cy, win, cell: Math.round(cell * 100) / 100, version: S.version, colour: S.colour3d };
}

function covers(have: Req, want: Req): boolean {
  return have.version === want.version && have.colour === want.colour && Math.hypot(have.cx - want.cx, have.cy - want.cy) < have.win * 0.2 && want.win <= have.win * 1.2 && want.win >= have.win / 3;
}

function clipBox(x0: number, y0: number, x1: number, y1: number, ext: number): THREE.Plane[] {
  // scene x = map x - ext / 2, scene z = ext / 2 - map y; each plane's negative side is the inside, so with clipIntersection only the inside of the box is cut away
  const xa = x0 - ext / 2, xb = x1 - ext / 2, za = ext / 2 - y1, zb = ext / 2 - y0;
  return [new THREE.Plane(new THREE.Vector3(1, 0, 0), -xb), new THREE.Plane(new THREE.Vector3(-1, 0, 0), xa), new THREE.Plane(new THREE.Vector3(0, 0, 1), -zb), new THREE.Plane(new THREE.Vector3(0, 0, -1), za)];
}

function patch(env: DetailEnv, n: number, win: number[], ground: Float32Array, wat: Float32Array, tex: THREE.Texture, texExtent: number[]): THREE.Group {
  const [x0, y0, x1, y1] = win;
  const e = env.extent;
  const pos = new Float32Array(n * n * 3);
  const uv = new Float32Array(n * n * 2);
  const dx = (x1 - x0) / (n - 1), dy = (y1 - y0) / (n - 1);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const k = i * n + j;
      const x = x0 + j * dx, y = y1 - i * dy;
      pos[k * 3] = x - e / 2;
      pos[k * 3 + 1] = ground[k] - env.sea;
      pos[k * 3 + 2] = e / 2 - y;
      uv[k * 2] = (x - texExtent[0]) / (texExtent[2] - texExtent[0]);
      uv[k * 2 + 1] = (y - texExtent[1]) / (texExtent[3] - texExtent[1]);
    }
  }
  const idx = new Uint32Array((n - 1) * (n - 1) * 6);
  let t = 0;
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const a = i * n + j, b = a + 1, c = a + n, d = c + 1;
      idx[t++] = a; idx[t++] = c; idx[t++] = b;
      idx[t++] = b; idx[t++] = c; idx[t++] = d;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  const land = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: tex, roughness: 1, metalness: 0 }));
  const grp = new THREE.Group();
  grp.add(land);
  // the water of the window: only where there is any, each cell at its own level
  const wet = (k: number) => !Number.isNaN(wat[k]);
  const wpos: number[] = [];
  const widx: number[] = [];
  const map = new Int32Array(n * n).fill(-1);
  const vert = (i: number, j: number): number => {
    const k = i * n + j;
    if (map[k] < 0) {
      wpos.push(pos[k * 3], (wet(k) ? wat[k] : ground[k]) - env.sea, pos[k * 3 + 2]);
      map[k] = wpos.length / 3 - 1;
    }
    return map[k];
  };
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const a = i * n + j;
      if (!(wet(a) || wet(a + 1) || wet(a + n) || wet(a + n + 1))) continue;
      const va = vert(i, j), vb = vert(i, j + 1), vc = vert(i + 1, j), vd = vert(i + 1, j + 1);
      widx.push(va, vc, vb, vb, vc, vd);
    }
  }
  if (widx.length) {
    const wg = new THREE.BufferGeometry();
    wg.setAttribute("position", new THREE.Float32BufferAttribute(wpos, 3));
    wg.setIndex(widx);
    wg.computeVertexNormals();
    const wm = new THREE.Mesh(wg, new THREE.MeshStandardMaterial({ color: 0x2a74c0, transparent: true, opacity: 0.88, roughness: 0.25, metalness: 0.1, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
    wm.renderOrder = 2;
    grp.add(wm);
  }
  grp.scale.y = env.exag;
  return grp;
}

/** Ask for the window around (cx, cy) if the view needs one the current one does not cover, and swap it in. Resolves when settled. */
export async function updateDetail(env: DetailEnv, want: Req | null, mapCell: number, host: HTMLElement | null): Promise<void> {
  if (!want || !S.detail3d) {
    if (group || state !== "map") clearDetail(env);
    cellBadge(host, mapCell);
    env.done();
    return;
  }
  if (current && covers(current, want) && (state === "fine" || state === "loading")) return;
  ctl?.abort(new DOMException("superseded", "AbortError"));
  const mine = ++token;
  const c = (ctl = new AbortController());
  current = want;
  state = "loading";
  cellBadge(host, mapCell);
  const half = want.win / 2;
  const x0 = Math.max(0, Math.min(want.cx - half, env.extent - want.win)), y0 = Math.max(0, Math.min(want.cy - half, env.extent - want.win));
  const region = [x0, y0, x0 + want.win, y0 + want.win];
  try {
    const q = new URLSearchParams({ size: "513", cell: String(want.cell), x0: String(region[0]), y0: String(region[1]), x1: String(region[2]), y1: String(region[3]) });
    const [r, t] = await Promise.all([fetch(`/api/heightfield?${q}`, { signal: c.signal }), env.fetchTexture(1024, c.signal, region, want.cell)]);
    if (!r.ok) throw new Error(`detail: engine answered ${r.status}`);
    const meta = JSON.parse(r.headers.get("X-Heightfield") ?? "{}");
    const buf = await r.arrayBuffer();
    if (mine !== token) return;
    const n = meta.n as number;
    const grp = patch(env, n, meta.window_m as number[], new Float32Array(buf, 0, n * n), new Float32Array(buf, 4 * n * n, n * n), t.tex, t.extent);
    if (group) {
      env.scene.remove(group);
      group.traverse((o) => ((o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined)?.dispose());
    }
    group = grp;
    env.scene.add(grp);
    const w = meta.window_m as number[];
    const m = meta.cell_m * 4; // the map-grid terrain is cut away a few cells inside the patch's edge, so the two overlap there and no gap shows
    const planes = clipBox(w[0] + m, w[1] + m, w[2] - m, w[3] - m, env.extent);
    for (const mat of [env.surfaceMat, env.waterMat]) {
      if (!mat) continue;
      mat.clippingPlanes = planes;
      mat.clipIntersection = true;
      mat.needsUpdate = true;
    }
    currentCell = meta.cell_m as number;
    state = "fine";
  } catch (e) {
    if ((e as DOMException)?.name === "AbortError" || mine !== token) return;
    state = "error";
    current = null;
  } finally {
    if (mine === token) {
      cellBadge(host, mapCell);
      env.done();
    }
  }
}
