import * as THREE from "three";
import { badge, retrying, withTimeout } from "./loadstate";
import { baseRasterSettled } from "./map_raster";
import { call } from "./api";
import { clear, debounce, h } from "./dom";
import { S, changed, extentM, layerById, onChange } from "./store";
import type { Camera3D, Geometry, XY } from "./types";
import { cellBadge, clearDetail, DETAIL_SPAN_M, updateDetail, wanted, type DetailEnv } from "./detail_view";
import { hideStack, setStatusExtra, showStack } from "./map_status";

/**
 * The 3D view. A turntable camera with exactly the engine renderer's four parameters (azimuth: the compass direction the camera
 * looks FROM; elevation; distance, 1.0 = the whole map; vertical exaggeration), the same vertical field of view (36 degrees) and the
 * same target, so a saved 3D view looks the same here and in the engine's own render.
 * Scene axes: x east, y up (metres above sea level), z SOUTH (so the map's north edge is at -z). The terrain mesh is scaled in y by the
 * exaggeration; overlays draped on it live in a group scaled the same way.
 */

interface HF {
  n: number;
  extent: number;
  sea: number;
  min: number;
  max: number;
  version: number;
  final: boolean;
  ground: Float32Array;
  water: Float32Array;
  ramp: [number, number[]][];
}

const FOV = 36;
let root: HTMLElement | null = null;
let canvasHost: HTMLElement | null = null;
let renderer: THREE.WebGLRenderer | null = null;
let scene: THREE.Scene;
let camera: THREE.PerspectiveCamera;
let terrain: THREE.Mesh | null = null;
let water: THREE.Mesh | null = null;
let ghost: THREE.Mesh | null = null; // v5 W2: the guide mesh, see-through
let ghostKey = "";
let overlays: THREE.Group;
let hf: HF | null = null;
let hud: HTMLElement;
let legend: HTMLElement;
let underlay: HTMLImageElement | null = null; // the reference picture over the terrain in the photo-camera mode
let matchHud: HTMLElement | null = null;
let dirty = false;
let loadedKey = "";
let loadToken = 0;
let failure = "";
const ray = new THREE.Raycaster();

const rad = (d: number) => (d * Math.PI) / 180;
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export function is3DVisible(): boolean {
  return S.layout === "3d" || S.layout === "split";
}

// --------------------------------------------------------------------------- setup

function ensureRenderer(): boolean {
  if (renderer || failure) return !!renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
  } catch (e) {
    failure = `WebGL is not available here (${(e as Error).message}); the 3D view needs it`;
    renderer = null;
    return false;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0b0d10, 1);
  renderer.localClippingEnabled = true; // the close-up window cuts its place out of the map-grid terrain (detail_view.ts)
  canvasHost!.append(renderer.domElement);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(FOV, 1, 10, 1e6);
  overlays = new THREE.Group();
  scene.add(overlays);
  // light from the north-west like the engine's renderer
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x59503f, 0.75));
  const sun = new THREE.DirectionalLight(0xffffff, 1.55);
  sun.position.set(-0.5, 0.62, -0.6).multiplyScalar(1e5);
  scene.add(sun);
  wireControls(renderer.domElement);
  new ResizeObserver(() => resize()).observe(canvasHost!);
  resize();
  return true;
}

/** The solved camera of the reference the 3D view is locked to (photo-camera mode), or null. */
function matchCamera(): { cam: any; w: number; h: number; sha: string; name: string } | null {
  const m = S.matchRef;
  if (!m) return null;
  const l = layerById(m.id);
  const cam = l?.solve?.camera;
  if (!l || !cam || !l.image) return null;
  return { cam, w: l.image.width, h: l.image.height, sha: l.image.sha1, name: l.name };
}

function resize(): void {
  if (!renderer || !canvasHost) return;
  let w = Math.max(canvasHost.clientWidth, 16);
  let hh = Math.max(canvasHost.clientHeight, 16);
  const mc = matchCamera();
  let left = 0;
  let top = 0;
  if (mc) {
    // the photo-camera mode shows exactly the picture's frame: the canvas takes the picture's aspect, centred in the pane
    const k = Math.min(w / mc.w, hh / mc.h);
    const bw = Math.max(16, Math.floor(mc.w * k));
    const bh = Math.max(16, Math.floor(mc.h * k));
    left = Math.floor((w - bw) / 2);
    top = Math.floor((hh - bh) / 2);
    w = bw;
    hh = bh;
  }
  renderer.setSize(w, hh, false);
  const place = (el: HTMLElement) => {
    el.style.width = `${w}px`;
    el.style.height = `${hh}px`;
    el.style.position = "absolute";
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  };
  place(renderer.domElement);
  if (underlay) place(underlay);
  camera.aspect = w / hh;
  if (mc) camera.clearViewOffset();
  else camera.setViewOffset(w, hh, 0, -hh * 0.04, w, hh); // the engine's renderer puts the picture centre 4% of the height lower
  camera.updateProjectionMatrix();
  requestRender();
}

export function requestRender(): void {
  if (dirty || !renderer) return;
  dirty = true;
  requestAnimationFrame(() => {
    dirty = false;
    if (!renderer || !hf) return;
    applyCamera();
    renderer.render(scene, camera);
    scheduleDetail3D();
  });
}

/** The pieces of this file the close-up window (detail_view.ts) works with. */
function detailEnv(): DetailEnv {
  return {
    scene, extent: hf!.extent, sea: hf!.sea, exag: S.cam3d.vert_exag,
    surfaceMat: (terrain?.material as THREE.MeshStandardMaterial) ?? null, waterMat: (water?.material as THREE.MeshStandardMaterial) ?? null,
    fetchTexture: (size, signal, region, cell) => fetchTexture(size, signal, region, cell), done: requestRender,
  };
}

const scheduleDetail3D = debounce(() => {
  if (!hf || !renderer || !is3DVisible() || S.matchRef || S.final) {
    if (hf) { clearDetail(detailEnv()); cellBadge(canvasHost, hf.extent / (hf.n - 1)); }
    return;
  }
  const mapCell = hf.extent / (hf.n - 1);
  const span = S.cam3d.distance * hf.extent; // about the width of ground the picture shows (the engine's render frames it the same way)
  const want = span < DETAIL_SPAN_M ? wanted(S.pan3d.x + hf.extent / 2, hf.extent / 2 - S.pan3d.z, span, S.cam3d.elevation_deg, hf.extent, S.project?.world.metres_per_pixel ?? mapCell) : null;
  void updateDetail(detailEnv(), want, mapCell, canvasHost);
}, 350);

function targetY(): number {
  // the engine's target height: 0.3 x the 60th percentile of the (exaggerated) heights above sea, water at its own level, never below sea
  if (!hf) return 0;
  const n = hf.n;
  const vals: number[] = [];
  const step = Math.max(1, Math.floor(n / 64));
  for (let i = 0; i < n; i += step) {
    for (let j = 0; j < n; j += step) {
      const k = i * n + j;
      const w = hf.water[k];
      vals.push((Number.isNaN(w) ? hf.ground[k] : w) - hf.sea);
    }
  }
  vals.sort((a, b) => a - b);
  return Math.max(vals[Math.floor(vals.length * 0.6)] ?? 0, 0) * 0.3;
}

function applyCamera(): void {
  if (!hf) return;
  const mc = matchCamera();
  if (mc) {
    // photo-camera mode: the solved camera of the reference, at true vertical scale. World (x east, y north, z up) -> scene (x east, y up, z south).
    const e = hf.extent;
    const c = mc.cam;
    const sc = (v: number[]) => new THREE.Vector3(v[0], v[2], -v[1]);
    camera.position.set(c.position[0] - e / 2, c.position[2] - hf.sea, e / 2 - c.position[1]);
    camera.up.copy(sc(c.R[1]).multiplyScalar(-1));
    camera.lookAt(camera.position.clone().add(sc(c.R[2])));
    camera.fov = c.fov_v_deg;
    camera.aspect = mc.w / mc.h;
    camera.near = 5;
    camera.far = e * 10;
    camera.updateProjectionMatrix();
    if (terrain) terrain.scale.y = 1;
    if (water) water.scale.y = 1;
    if (ghost) ghost.scale.y = 1;
    overlays.scale.y = 1;
    return;
  }
  const c = S.cam3d;
  const az = rad(c.azimuth_deg);
  const el = rad(clamp(c.elevation_deg, 5, 89.5));
  const exag = c.vert_exag;
  const target = new THREE.Vector3(S.pan3d.x, targetY() * exag, S.pan3d.z);
  const D = Math.max(0.01, c.distance) * hf.extent * 1.55;
  camera.position.set(target.x + D * Math.sin(az) * Math.cos(el), target.y + D * Math.sin(el), target.z - D * Math.cos(az) * Math.cos(el));
  camera.up.set(0, 1, 0);
  camera.lookAt(target);
  camera.fov = FOV;
  camera.near = D * 0.02;
  camera.far = D * 6 + hf.extent * 2;
  camera.updateProjectionMatrix();
  if (terrain) terrain.scale.y = exag;
  if (water) water.scale.y = exag;
  if (ghost) ghost.scale.y = exag;
  overlays.scale.y = exag;
  scene.children.forEach((o) => { if (o.type === "Group" && o !== overlays) o.scale.y = exag; }); // the close-up window (detail_view.ts)
}

/** Keep the photo-camera mode's pieces (underlay picture, blend slider, canvas frame) in step with the state. */
function syncMatch(): void {
  const mc = matchCamera();
  if (S.matchRef && !mc) S.matchRef = null; // the reference was deleted or lost its camera
  if (underlay) {
    if (mc) {
      const src = `/api/reference/${S.matchRef!.id}/image?v=${mc.sha}`;
      if (underlay.getAttribute("data-src") !== src) {
        underlay.setAttribute("data-src", src);
        underlay.src = src;
      }
      underlay.style.opacity = String(S.matchRef!.blend);
    }
    underlay.style.display = mc ? "block" : "none";
  }
  if (hud) hud.style.display = mc ? "none" : ""; // the free-camera controls make no sense while the camera is the photo's
  if (matchHud) {
    matchHud.hidden = !mc;
    const lab = matchHud.querySelector(".matchname") as HTMLElement | null;
    if (lab && mc) lab.textContent = `photo camera: ${mc.name}`;
    const sl = matchHud.querySelector("input") as HTMLInputElement | null;
    if (sl && mc && document.activeElement !== sl) sl.value = String(S.matchRef!.blend);
  }
  resize();
}

// --------------------------------------------------------------------------- controls

function wireControls(el: HTMLCanvasElement): void {
  let drag: { x: number; y: number; shift: boolean; pan: boolean } | null = null;
  el.addEventListener("pointerdown", (e) => {
    if (S.matchRef) return; // the photo camera is fixed: leave the mode to orbit again
    drag = { x: e.clientX, y: e.clientY, shift: e.shiftKey && e.button === 0, pan: e.button === 2 || e.button === 1 }; // v8 A3: right or middle drag pans, left drag orbits, shift-drag changes the exaggeration
    el.setPointerCapture(e.pointerId);
    hideStack();
  });
  el.addEventListener("contextmenu", (e) => e.preventDefault());
  el.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.pan) {
        panBy(dx, dy, el.clientHeight || 600);
      } else if (drag.shift) S.cam3d.vert_exag = clamp(S.cam3d.vert_exag * Math.exp(-dy * 0.01), 0.2, 10);
      else {
        S.cam3d.azimuth_deg = (((S.cam3d.azimuth_deg + dx * 0.4) % 360) + 360) % 360;
        S.cam3d.elevation_deg = clamp(S.cam3d.elevation_deg + dy * 0.3, 5, 89.5);
      }
      syncHud();
      requestRender();
      return;
    }
    hover(e);
  });
  const up = (e: PointerEvent) => {
    drag = null;
    try {
      el.releasePointerCapture(e.pointerId);
    } catch {
      /* not captured */
    }
  };
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
  el.addEventListener("pointerleave", () => {
    hideStack();
    setStatusExtra("");
  });
  el.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (S.matchRef) return;
      S.cam3d.distance = clamp(S.cam3d.distance * Math.exp(e.deltaY * 0.0012), 0.01, 5);
      syncHud();
      requestRender();
    },
    { passive: false },
  );
}

/** v8 A3: move the point the camera looks at, as if the ground were grabbed and dragged (dx, dy in screen pixels). */
function panBy(dx: number, dy: number, heightPx: number): void {
  if (!hf) return;
  const az = rad(S.cam3d.azimuth_deg);
  const D = Math.max(0.01, S.cam3d.distance) * hf.extent * 1.55;
  const k = D / Math.max(heightPx, 100);
  const lim = hf.extent * 0.6;
  S.pan3d.x = clamp(S.pan3d.x + (Math.cos(az) * dx - Math.sin(az) * dy) * k, -lim, lim);
  S.pan3d.z = clamp(S.pan3d.z + (Math.sin(az) * dx + Math.cos(az) * dy) * k, -lim, lim);
}

/** Arrow keys in the 3D view: pan by a tenth of the visible ground. */
export function nudge3D(dir: "left" | "right" | "up" | "down"): boolean {
  if (!hf) return false;
  const h = renderer?.domElement.clientHeight ?? 600;
  const step = h / 10;
  panBy(dir === "left" ? step : dir === "right" ? -step : 0, dir === "up" ? step : dir === "down" ? -step : 0, h);
  syncHud();
  requestRender();
  return true;
}

export function zoom3D(dir: 1 | -1): void {
  S.cam3d.distance = clamp(S.cam3d.distance * (dir > 0 ? 0.8 : 1.25), 0.01, 5);
  syncHud();
  requestRender();
}

export function resetPan3D(): void {
  S.pan3d.x = 0;
  S.pan3d.z = 0;
  if (renderer) requestRender();
}

/** The map point (metres, y north) under a screen position, or null. */
export function pick(clientX: number, clientY: number): { x: number; y: number; height: number } | null {
  if (!renderer || !terrain || !hf) return null;
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -(((clientY - r.top) / r.height) * 2 - 1));
  applyCamera();
  camera.updateMatrixWorld();
  terrain.updateMatrixWorld();
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObject(terrain, false)[0];
  if (!hit) return null;
  const e = hf.extent;
  return { x: hit.point.x + e / 2, y: e / 2 - hit.point.z, height: hit.point.y / (S.matchRef ? 1 : S.cam3d.vert_exag) + hf.sea };
}

const hoverStack = debounce(async (x: number, y: number, px: number[]) => {
  try {
    showStack(await call<any>("sample", { at: "stack", args: { x, y, space: "m" } }), px);
  } catch {
    /* off the map */
  }
}, 120);

function hover(e: PointerEvent): void {
  const p = pick(e.clientX, e.clientY);
  if (!p) {
    setStatusExtra("");
    hideStack();
    return;
  }
  setStatusExtra(`3D: x ${p.x.toFixed(0)} m, y ${p.y.toFixed(0)} m, height ${p.height.toFixed(1)} m`);
  if (e.altKey) {
    const c = document.getElementById("center")!.getBoundingClientRect();
    hoverStack(p.x, p.y, [e.clientX - c.left, e.clientY - c.top]);
  } else hideStack();
}

// --------------------------------------------------------------------------- data

async function fetchHF(n: number, signal?: AbortSignal): Promise<HF> {
  const r = await fetch(`/api/heightfield?size=${n}${S.final ? "&final=1" : ""}`, { signal });
  if (!r.ok) throw new Error(`heightfield: ${r.status}`);
  const meta = JSON.parse(r.headers.get("X-Heightfield") ?? "{}");
  const buf = await r.arrayBuffer();
  const m = meta.n as number;
  return {
    n: m,
    extent: meta.extent_m,
    sea: meta.sea_level_m,
    min: meta.min_m,
    max: meta.max_m,
    version: meta.version,
    final: !!meta.final,
    ground: new Float32Array(buf, 0, m * m),
    water: new Float32Array(buf, 4 * m * m, m * m),
    ramp: meta.ramp ?? [],
  };
}

async function fetchTexture(size: number, signal?: AbortSignal, region?: number[], cell?: number): Promise<{ tex: THREE.Texture; extent: number[] }> {
  const q = new URLSearchParams({ view: S.colour3d === "height" ? "height" : "surface", size: String(size), v: String(S.version) });
  if (S.final) q.set("final", "1");
  if (region && cell) {
    q.set("x0", String(region[0])); q.set("y0", String(region[1])); q.set("x1", String(region[2])); q.set("y1", String(region[3])); q.set("cell", String(cell));
  }
  const r = await fetch(`/api/raster?${q}`, { signal });
  if (!r.ok) throw new Error(`the terrain colours: engine answered ${r.status}`);
  const extent = JSON.parse(r.headers.get("X-Image-Extent") ?? "null");
  if (!extent) throw new Error("the terrain colours came without their extent");
  const bmp = await createImageBitmap(await r.blob(), { imageOrientation: "flipY" }); // ImageBitmap textures ignore flipY: flip while decoding
  const tex = new THREE.Texture(bmp as unknown as HTMLImageElement);
  tex.flipY = false;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return { tex, extent };
}

function buildTerrain(d: HF, tex: THREE.Texture, extent: number[]): void {
  const n = d.n;
  const e = d.extent;
  const geo = terrain && (terrain.geometry as THREE.BufferGeometry).getAttribute("position").count === n * n ? (terrain.geometry as THREE.BufferGeometry) : null;
  const g = geo ?? new THREE.BufferGeometry();
  const pos = geo ? (g.getAttribute("position") as THREE.BufferAttribute) : new THREE.BufferAttribute(new Float32Array(n * n * 3), 3);
  const uv = geo ? (g.getAttribute("uv") as THREE.BufferAttribute) : new THREE.BufferAttribute(new Float32Array(n * n * 2), 2);
  const ex0 = extent?.[0] ?? 0;
  const ex1 = extent?.[2] ?? e;
  const ey0 = extent?.[1] ?? 0;
  const ey1 = extent?.[3] ?? e;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const k = i * n + j;
      const x = (j / (n - 1)) * e;
      const y = e - (i / (n - 1)) * e; // map y (north) of row i
      pos.setXYZ(k, x - e / 2, d.ground[k] - d.sea, (i / (n - 1)) * e - e / 2);
      uv.setXY(k, (x - ex0) / (ex1 - ex0), (y - ey0) / (ey1 - ey0));
    }
  }
  if (!geo) {
    g.setAttribute("position", pos);
    g.setAttribute("uv", uv);
    const idx = new Uint32Array((n - 1) * (n - 1) * 6);
    let t = 0;
    for (let i = 0; i < n - 1; i++) {
      for (let j = 0; j < n - 1; j++) {
        const a = i * n + j;
        const b = a + 1;
        const c = a + n;
        const dd = c + 1;
        idx[t++] = a; idx[t++] = c; idx[t++] = b;
        idx[t++] = b; idx[t++] = c; idx[t++] = dd;
      }
    }
    g.setIndex(new THREE.BufferAttribute(idx, 1));
  }
  pos.needsUpdate = true;
  uv.needsUpdate = true;
  g.computeVertexNormals();
  g.computeBoundingSphere();
  g.computeBoundingBox();
  if (!terrain) {
    terrain = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: tex, roughness: 1, metalness: 0 }));
    scene.add(terrain);
  } else {
    const mat = terrain.material as THREE.MeshStandardMaterial;
    mat.map?.dispose();
    mat.map = tex;
    mat.needsUpdate = true;
    terrain.geometry = g;
  }
  buildWater(d);
}

/** The water as its own translucent surface, only where there is water (sea, lakes, river channels), each cell at its own level. */
function buildWater(d: HF): void {
  const n = d.n;
  const e = d.extent;
  const wet = (k: number) => !Number.isNaN(d.water[k]);
  const pos: number[] = [];
  const index: number[] = [];
  const map = new Int32Array(n * n).fill(-1);
  const vert = (i: number, j: number): number => {
    const k = i * n + j;
    if (map[k] >= 0) return map[k];
    const y = (wet(k) ? d.water[k] : d.ground[k]) - d.sea;
    pos.push((j / (n - 1)) * e - e / 2, y, (i / (n - 1)) * e - e / 2);
    map[k] = pos.length / 3 - 1;
    return map[k];
  };
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const a = i * n + j;
      if (!(wet(a) || wet(a + 1) || wet(a + n) || wet(a + n + 1))) continue;
      const va = vert(i, j), vb = vert(i, j + 1), vc = vert(i + 1, j), vd = vert(i + 1, j + 1);
      index.push(va, vc, vb, vb, vc, vd);
    }
  }
  if (water) {
    scene.remove(water);
    water.geometry.dispose();
    water = null;
  }
  if (!index.length) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(index);
  g.computeVertexNormals();
  water = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x2a74c0, transparent: true, opacity: 0.88, roughness: 0.25, metalness: 0.1, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
  water.renderOrder = 2;
  scene.add(water);
}

const reload = debounce(() => void load(), 50);

let loadCtl: AbortController | null = null;

async function load(): Promise<void> {
  if (!is3DVisible() || !S.project || !ensureRenderer()) return;
  const key = `${S.version}|${S.final}|${S.colour3d}`;
  if (key === loadedKey && hf) return;
  const token = ++loadToken;
  loadCtl?.abort(new DOMException("superseded", "AbortError")); // v8 A2: a newer request makes the old one pointless
  const wanted = () => token === loadToken && is3DVisible();
  const res = S.project.world.resolution;
  const coarse = Math.min(385, res);
  await baseRasterSettled(2500); // the 2D picture first: it is what the person looks at while the mesh comes
  if (!wanted()) return;
  // progressive: a coarse mesh first so an edit shows at once, the fine one when nothing else happened meanwhile. A failure is asked for again (loadstate.retrying) with a badge.
  const first = await retrying("3d", "the terrain", async (signal) => ({ d: await fetchHF(coarse, signal), t: await fetchTexture(512, signal) }), wanted, (c) => (loadCtl = c));
  if (!first || !wanted()) return;
  try {
    hf = first.d;
    buildTerrain(first.d, first.t.tex, first.t.extent);
    loadedKey = key;
    clearDetail(detailEnv()); // a new document version: the close-up window is out of date
    scheduleDetail3D();
    drawOverlays();
    syncHud();
    requestRender();
    failure = "";
    if (res > coarse) {
      await new Promise((r) => setTimeout(r, 150));
      if (!wanted()) return;
      const ctl = (loadCtl = new AbortController());
      const to = withTimeout(ctl);
      try {
        const [d2, t2] = await Promise.all([fetchHF(Math.min(1025, res), to.signal), fetchTexture(1024, to.signal)]);
        if (!wanted()) return;
        hf = d2;
        buildTerrain(d2, t2.tex, t2.extent);
        scheduleDetail3D();
        drawOverlays();
        syncHud();
        requestRender();
      } catch {
        /* the coarse terrain is already on screen; the fine one is a bonus */
      } finally {
        to.done();
      }
    }
  } catch (e) {
    failure = `3D view: ${(e as Error).message}`;
    badge("3d", "error", failure);
    syncHud();
  }
}

// --------------------------------------------------------------------------- the guide mesh as a ghost

/** Build / mesh / both: the first visible guide mesh as a translucent surface over (or instead of) the build. Same camera, so it can be orbited alone. */
async function syncGhost(): Promise<void> {
  if (!scene) return;
  const lay = (S.project?.layers ?? []).find((l) => l.type === "mesh" && l.visible && l.source);
  const mode = S.ghost;
  const sel = document.getElementById("ghost3d") as HTMLSelectElement | null;
  if (sel && sel.value !== mode) sel.value = mode;
  if (!lay || mode === "build") {
    if (ghost) ghost.visible = false;
    if (terrain) terrain.visible = true;
    requestRender();
    return;
  }
  const key = JSON.stringify([lay.id, lay.source, lay.axis, lay.units_m, lay.place, S.project?.world]);
  if (key !== ghostKey || !ghost) {
    ghostKey = key;
    try {
      const r = await call<{ size: number; extent_m: number; sea_m: number; heights: (number | null)[][] }>("sample", { at: "mesh_heights", args: { layer: lay.id, size: 257 } });
      if (key !== ghostKey) return;
      const n = r.size;
      const pos = new Float32Array(n * n * 3);
      const ok = new Uint8Array(n * n);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          const v = r.heights[i][j];
          const k = i * n + j;
          ok[k] = v === null ? 0 : 1;
          pos[k * 3] = (j / (n - 1)) * r.extent_m - r.extent_m / 2;
          pos[k * 3 + 1] = v === null ? 0 : v;
          pos[k * 3 + 2] = (i / (n - 1)) * r.extent_m - r.extent_m / 2;
        }
      const idx: number[] = [];
      for (let i = 0; i < n - 1; i++)
        for (let j = 0; j < n - 1; j++) {
          const a = i * n + j;
          const b = a + 1;
          const c = a + n;
          const d = c + 1;
          if (ok[a] && ok[b] && ok[c] && ok[d]) idx.push(a, c, b, b, c, d);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      if (ghost) {
        ghost.geometry.dispose();
        ghost.geometry = g;
      } else {
        ghost = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x9fc4ff, roughness: 1, metalness: 0, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false }));
        ghost.renderOrder = 3;
        scene.add(ghost);
      }
    } catch (e) {
      failure = `guide mesh: ${(e as Error).message}`;
      syncHud();
      return;
    }
  }
  ghost.visible = true;
  (ghost.material as THREE.MeshStandardMaterial).opacity = mode === "mesh" ? 1 : Math.min(Math.max(Number(lay.opacity ?? 0.5), 0.05), 1);
  (ghost.material as THREE.MeshStandardMaterial).depthWrite = mode === "mesh";
  if (terrain) terrain.visible = mode !== "mesh";
  applyCamera();
  requestRender();
}

// --------------------------------------------------------------------------- draped overlays

function groundAt(x: number, y: number): number {
  if (!hf) return 0;
  const n = hf.n;
  const fx = clamp((x / hf.extent) * (n - 1), 0, n - 1);
  const fy = clamp(((hf.extent - y) / hf.extent) * (n - 1), 0, n - 1);
  const j = Math.min(Math.floor(fx), n - 2);
  const i = Math.min(Math.floor(fy), n - 2);
  const tx = fx - j;
  const ty = fy - i;
  const g = hf.ground;
  const a = g[i * n + j], b = g[i * n + j + 1], c = g[(i + 1) * n + j], d = g[(i + 1) * n + j + 1];
  const wv = (k: number, gv: number) => (Number.isNaN(hf!.water[k]) ? gv : Math.max(gv, hf!.water[k]));
  const top = wv(i * n + j, a) * (1 - tx) + wv(i * n + j + 1, b) * tx;
  const bot = wv((i + 1) * n + j, c) * (1 - tx) + wv((i + 1) * n + j + 1, d) * tx;
  return (top * (1 - ty) + bot * ty) - hf.sea;
}

function drape(pts: XY[], closed: boolean): THREE.Vector3[] {
  if (!hf) return [];
  const step = hf.extent / (hf.n - 1);
  const out: THREE.Vector3[] = [];
  const lift = hf.extent * 0.0012;
  const seg = (a: XY, b: XY) => {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const k = Math.max(1, Math.ceil(L / step));
    for (let s = 0; s < k; s++) {
      const x = a[0] + ((b[0] - a[0]) * s) / k;
      const y = a[1] + ((b[1] - a[1]) * s) / k;
      out.push(new THREE.Vector3(x - hf!.extent / 2, groundAt(x, y) + lift, hf!.extent / 2 - y));
    }
  };
  for (let i = 0; i + 1 < pts.length; i++) seg(pts[i], pts[i + 1]);
  if (closed && pts.length > 2) seg(pts[pts.length - 1], pts[0]);
  const last = pts[pts.length - 1];
  if (!closed && last) out.push(new THREE.Vector3(last[0] - hf.extent / 2, groundAt(last[0], last[1]) + lift, hf.extent / 2 - last[1]));
  return out;
}

function pinSprite(label: string, colour: string, alpha: number): THREE.Sprite {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  g.globalAlpha = alpha;
  g.fillStyle = colour;
  g.strokeStyle = "#000";
  g.lineWidth = 4;
  g.beginPath();
  g.arc(32, 32, 24, 0, Math.PI * 2);
  g.fill();
  g.stroke();
  g.fillStyle = "#fff";
  g.font = "bold 28px sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(label, 32, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, sizeAttenuation: false }));
  sp.scale.set(0.035, 0.035, 1);
  sp.renderOrder = 5;
  return sp;
}

/** A deck (v8 C2): a slab as a prism from its top heights down by its thickness, a model as its triangles; semi-transparent unless the deck is set opaque. The selected deck is drawn a little brighter. */
function drawDeck(g: Geometry): void {
  if (!hf) return;
  const ext = hf.extent, sea = hf.sea;
  const P = (x: number, y: number, h: number) => new THREE.Vector3(x - ext / 2, h - sea, ext / 2 - y);
  const pos: number[] = [];
  const tri = (a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3) => pos.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
  if (g.form === "mesh" && g.mesh) {
    const V = g.mesh.positions; // [x, y(map), z(height)]
    for (const f of g.mesh.index) {
      const [a, b, c] = f.map((i) => P(V[i][0], V[i][1], V[i][2]));
      tri(a, b, c);
    }
  } else if (g.form === "slab" && g.top_heights && g.outline.length >= 3) {
    const ring = g.outline.slice();
    if (ring.length > 1 && ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1]) ring.pop();
    const th = g.thickness_m ?? 1;
    const tops = g.top_heights.slice(0, ring.length).map((v) => v ?? 0);
    const cont = ring.map((p) => new THREE.Vector2(p[0], p[1]));
    const faces = THREE.ShapeUtils.triangulateShape(cont, []);
    for (const [a, b, c] of faces) {
      tri(P(ring[a][0], ring[a][1], tops[a]), P(ring[b][0], ring[b][1], tops[b]), P(ring[c][0], ring[c][1], tops[c]));
      tri(P(ring[c][0], ring[c][1], tops[c] - th), P(ring[b][0], ring[b][1], tops[b] - th), P(ring[a][0], ring[a][1], tops[a] - th));
    }
    for (let i = 0; i < ring.length; i++) {
      const j = (i + 1) % ring.length;
      const a = P(ring[i][0], ring[i][1], tops[i]), b = P(ring[j][0], ring[j][1], tops[j]);
      const a2 = P(ring[i][0], ring[i][1], tops[i] - th), b2 = P(ring[j][0], ring[j][1], tops[j] - th);
      tri(a, a2, b);
      tri(b, a2, b2);
    }
  }
  if (!pos.length) return;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.computeVertexNormals();
  const sel = g.id === S.selected;
  const opaque = !!g.opaque;
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: sel ? "#ffe9a0" : "#d8d0b8", transparent: !opaque, opacity: opaque ? 1 : 0.55, side: THREE.DoubleSide, depthWrite: opaque }));
  mesh.renderOrder = 3;
  overlays.add(mesh);
  if (g.outline?.length && g.top_heights) {
    const tops = g.top_heights;
    const v = g.outline.map((p, i) => P(p[0], p[1], tops[i] ?? 0));
    const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(v), new THREE.LineBasicMaterial({ color: "#fff" }));
    line.renderOrder = 4;
    overlays.add(line);
  }
}

const STATUS_ALPHA: Record<string, number> = { open: 1, acknowledged: 0.75, done: 0.4 };

function drawOverlays(): void {
  if (!overlays || !hf) return;
  while (overlays.children.length) {
    const o = overlays.children.pop() as THREE.Object3D;
    (o as any).geometry?.dispose?.();
  }
  const add = (pts: XY[], colour: string, closed: boolean, alpha = 1) => {
    const v = drape(pts, closed);
    if (v.length < 2) return;
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(v), new THREE.LineBasicMaterial({ color: colour, transparent: alpha < 1, opacity: alpha, depthTest: true }));
    line.renderOrder = 4;
    overlays.add(line);
  };
  // the selected layer's footprint
  const g = S.geometry.find((x) => x.id === S.selected);
  if (g && g.visible) {
    if (g.outline?.length) add(g.outline, "#ffd23f", true);
    for (const pl of g.polylines ?? []) add(pl.points, "#ffd23f", false);
    if (g.type === "hill" && g.outline?.length) add(g.outline, "#ffd23f", true);
    if (g.type === "ridge") {
      for (const ln of g.crest_lines ?? []) add(ln, "#ffd23f", false); // the crest and the foot outline on the terrain
      for (const ln of g.foot_lines ?? []) add(ln, "#e8d8c0", false, 0.7);
    }
  }
  for (const dg of S.geometry) if (dg.type === "deck" && dg.visible) drawDeck(dg);
  // markup and pins
  for (const lay of S.project?.layers ?? []) {
    if (lay.type !== "markup" || !lay.visible) continue;
    (lay.items as any[]).forEach((it, i) => {
      const a = STATUS_ALPHA[it.status] ?? 1;
      const pts = it.points as XY[];
      if (it.kind === "pin" || it.kind === "text") {
        const [x, y] = pts[0];
        const sp = pinSprite(it.kind === "pin" ? String(i + 1) : "T", lay.colour, a);
        sp.position.set(x - hf!.extent / 2, groundAt(x, y) + hf!.extent * 0.004, hf!.extent / 2 - y);
        overlays.add(sp);
      } else add(pts, lay.colour, it.kind === "polygon", a);
    });
  }
}

// --------------------------------------------------------------------------- the panel

function legendEl(): HTMLElement {
  const box = h("div", { class: "legend3d", hidden: true });
  return box;
}

function syncLegend(): void {
  if (!legend) return;
  legend.hidden = !(hf && S.colour3d === "height" && hf.version >= 0);
  if (legend.hidden || !hf) return;
  const lo = hf.min - hf.sea;
  const hi = hf.max - hf.sea;
  const stops: string[] = [];
  const interp = (v: number): number[] => {
    const r = hf!.ramp;
    if (!r.length) return [128, 128, 128];
    if (v <= r[0][0]) return r[0][1];
    for (let i = 1; i < r.length; i++) {
      if (v <= r[i][0]) {
        const t = (v - r[i - 1][0]) / (r[i][0] - r[i - 1][0]);
        return r[i - 1][1].map((c, k) => Math.round(c + (r[i][1][k] - c) * t));
      }
    }
    return r[r.length - 1][1];
  };
  for (let i = 0; i <= 12; i++) {
    const v = hi - ((hi - lo) * i) / 12;
    const c = interp(v);
    stops.push(`rgb(${c[0]},${c[1]},${c[2]}) ${(i / 12) * 100}%`);
  }
  clear(legend);
  legend.append(
    h("div", { class: "lg-bar", style: { background: `linear-gradient(to bottom, ${stops.join(",")})` } }),
    h("div", { class: "lg-labels" }, h("span", {}, `${hi.toFixed(0)} m`), h("span", {}, "m above sea"), h("span", {}, `${lo.toFixed(0)} m`)),
  );
}

function syncHud(): void {
  if (!hud) return;
  const c = S.cam3d;
  const set = (k: keyof Camera3D, v: number) => {
    const el = hud.querySelector(`[data-k="cam.${k}"]`) as HTMLInputElement | null;
    if (el && document.activeElement !== el) el.value = String(Math.round(v * 100) / 100);
  };
  (Object.keys(c) as (keyof Camera3D)[]).forEach((k) => set(k, c[k]));
  const msg = hud.querySelector(".msg3d") as HTMLElement | null;
  if (msg) msg.textContent = failure;
  if (hf) cellBadge(canvasHost, hf.extent / (hf.n - 1));
  syncLegend();
}

function camField(k: keyof Camera3D, label: string, min: number, max: number, step: number): HTMLElement {
  const inp = h("input", { type: "number", "data-k": `cam.${k}`, min: String(min), max: String(max), step: String(step), value: String(S.cam3d[k]) });
  inp.addEventListener("change", () => {
    const v = Number(inp.value);
    if (Number.isFinite(v)) {
      S.cam3d[k] = clamp(v, min, max);
      syncHud();
      requestRender();
    }
  });
  return h("label", { class: "camf", title: label }, h("span", {}, label), inp);
}

export function setCamera(c: Partial<Camera3D>): void {
  Object.assign(S.cam3d, c);
  syncHud();
  requestRender();
}

export function initView3D(): void {
  root = document.getElementById("view3d");
  if (!root) return;
  canvasHost = h("div", { class: "canvashost" });
  legend = legendEl();
  hud = h("div", { class: "hud3d" },
    camField("azimuth_deg", "azimuth", -720, 720, 5),
    camField("elevation_deg", "elev", 5, 89.5, 1),
    camField("distance", "dist", 0.01, 5, 0.01),
    camField("vert_exag", "exag", 0.2, 10, 0.1),
    h("select", { id: "colour3d", title: "colour the terrain by surface or by height", onchange: (e: Event) => { S.colour3d = (e.target as HTMLSelectElement).value as "surface" | "height"; changed("view3d"); } },
      h("option", { value: "surface", selected: S.colour3d === "surface" }, "surface"), h("option", { value: "height", selected: S.colour3d === "height" }, "height")),
    h("select", { id: "ghost3d", title: "show the build, the guide mesh, or both (the mesh see-through)", onchange: (e: Event) => { S.ghost = (e.target as HTMLSelectElement).value as "build" | "mesh" | "both"; changed("view3d"); void syncGhost(); } },
      h("option", { value: "build", selected: S.ghost === "build" }, "build"), h("option", { value: "mesh", selected: S.ghost === "mesh" }, "mesh"), h("option", { value: "both", selected: S.ghost === "both" }, "both")),
    h("label", { class: "camf", title: "when zoomed in so the ground in view spans under about 500 m, ask the engine for that part on a finer grid (the first time on a big map can take a while)" }, h("span", {}, "fine detail"),
      h("input", { type: "checkbox", "data-k": "detail3d", checked: S.detail3d, onchange: (e: Event) => { S.detail3d = (e.target as HTMLInputElement).checked; if (hf) { clearDetail(detailEnv()); } scheduleDetail3D(); requestRender(); } })),
    h("button", { title: "back to the default camera", onclick: () => { resetPan3D(); setCamera({ azimuth_deg: 180, elevation_deg: 35, distance: 1, vert_exag: 1.5 }); } }, "Reset"),
    h("span", { class: "msg3d" }),
    h("span", { class: "hint3d" }, "left-drag: orbit · right-drag: pan · wheel: zoom · shift-drag: exaggeration · Alt+hover: why this height"),
  );
  underlay = h("img", { class: "refunder", alt: "reference picture", draggable: false, style: { display: "none" } });
  canvasHost.append(underlay);
  matchHud = h("div", { class: "hud3d matchhud", hidden: true },
    h("b", { class: "matchname" }, ""),
    h("span", { class: "dim" }, "terrain"),
    h("input", { type: "range", min: "0", max: "1", step: "0.05", value: "0.5", "data-k": "matchblend", title: "blend between the terrain (left) and the photo (right)", oninput: (e: Event) => { if (S.matchRef) { S.matchRef.blend = Number((e.target as HTMLInputElement).value); syncMatch(); } } }),
    h("span", { class: "dim" }, "photo"),
    h("button", { "data-k": "matchleave", title: "back to the free camera", onclick: () => { S.matchRef = null; changed("view3d"); syncMatch(); requestRender(); } }, "Leave photo camera"),
  );
  root.append(canvasHost, hud, matchHud, legend);
  document.getElementById("center")!.className = `l-${S.layout}`;
  onChange((what) => {
    if (what.has("layout")) document.getElementById("center")!.className = `l-${S.layout}`;
    if (!is3DVisible()) return;
    if (what.has("layout")) {
      reload();
      syncMatch();
      window.setTimeout(resize, 0);
    }
    if (what.has("view3d") || what.has("project") || what.has("geometry") || what.has("layout")) void syncGhost();
    if (what.has("view3d") || what.has("project")) syncMatch();
    if (what.has("view3d")) syncHud();
    if (what.has("project") || what.has("final") || what.has("view3d")) reload();
    if (hf && (what.has("selection") || what.has("geometry") || what.has("project"))) {
      drawOverlays();
      requestRender();
    }
  });
  (window as any).__ig3d = {
    state: () => ({ ready: !!hf, n: hf?.n ?? 0, version: hf?.version ?? -1, failure, camera: { ...S.cam3d }, extent: hf?.extent ?? extentM(), overlays: overlays?.children.length ?? 0, water: !!water }),
    /** non-background pixel statistics of what the canvas shows (a test for 'it drew something') */
    stats: () => {
      if (!renderer) return null;
      requestRender();
      const src = renderer.domElement;
      renderer.render(scene, camera);
      const c = document.createElement("canvas");
      c.width = 128;
      c.height = Math.max(1, Math.round((128 * src.height) / src.width));
      const g = c.getContext("2d")!;
      g.drawImage(src, 0, 0, c.width, c.height);
      const d = g.getImageData(0, 0, c.width, c.height).data;
      let nonBg = 0;
      let sum = 0;
      let sum2 = 0;
      for (let i = 0; i < d.length; i += 4) {
        const l = (d[i] + d[i + 1] + d[i + 2]) / 3;
        sum += l;
        sum2 += l * l;
        if (Math.abs(d[i] - 11) + Math.abs(d[i + 1] - 13) + Math.abs(d[i + 2] - 16) > 12) nonBg++;
      }
      const n = d.length / 4;
      return { nonBackground: nonBg / n, mean: sum / n, std: Math.sqrt(Math.max(0, sum2 / n - (sum / n) ** 2)), w: c.width, h: c.height };
    },
    pick,
    setCamera,
    /** photo-camera mode: whether it is on, and where a world point (x, y metres; z above sea) lands in the picture's pixels */
    match: () => {
      const mc = matchCamera();
      return mc ? { on: true, w: mc.w, h: mc.h, name: mc.name, fov: camera.fov, aspect: camera.aspect, canvas: renderer ? [renderer.domElement.clientWidth, renderer.domElement.clientHeight] : null } : { on: false };
    },
    project: (x: number, y: number, z: number) => {
      const mc = matchCamera();
      if (!mc || !hf || !renderer) return null;
      applyCamera();
      camera.updateMatrixWorld();
      const v = new THREE.Vector3(x - hf.extent / 2, z - hf.sea, hf.extent / 2 - y).project(camera);
      return [((v.x + 1) / 2) * mc.w, ((1 - v.y) / 2) * mc.h, v.z];
    },
  };
}
