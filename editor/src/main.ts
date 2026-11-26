import "ol/ol.css";
import "./style.css";
import { call, connectEvents, lineOf, getJSON, type EngineEvent } from "./api";
import { initBottom, loadVariants } from "./bottom";
import { initView3D } from "./view3d";
import { markupSrc } from "./markupmap";
import { applyView } from "./toolbar";
import { initLayers } from "./layers";
import { initMap, coords, getMap, hooks, flashLayer, cancelDrawing, fitAll, nudgeView, zoomView, deckJoins } from "./map";
import { nudge3D, zoom3D, resetPan3D, is3DVisible } from "./view3d";
import { setDebugRaster } from "./map_raster";
import { initProps } from "./props";
import { mergeSelected, refreshProposals, renderProposalBar, unmergeSelected } from "./selection_ui";
import { initFlying } from "./flying";
import { initRefUI } from "./refui";
import { refresh } from "./refresh";
import { badges } from "./loadstate";
import { baseLayer } from "./map_raster";
import { initLagIndicator, noteLiveVersion } from "./lag";
import { showChange } from "./change";
import { S, changed, layerByName, onChange } from "./store";
import { initToolbar, redoLast, undoLast } from "./toolbar";
import { contextShortcutOk } from "./toolbar_ctx";
import type { Schema } from "./types";
import { toast } from "./dom";
import { initErrorHandlers } from "./errorbox";
import { loadVersion } from "./help";

/** The draggable split between the layers and properties panels. The height is a per-viewer preference. */
function initSplit(): void {
  const side = document.getElementById("side");
  const split = document.getElementById("split");
  const layers = document.getElementById("layers");
  if (!side || !split || !layers) return;
  try {
    const saved = localStorage.getItem("ridgelifter.layersH");
    if (saved) layers.style.setProperty("--layers-h", saved);
  } catch {
    /* no storage: default split */
  }
  split.addEventListener("pointerdown", (e) => {
    split.setPointerCapture(e.pointerId);
    split.classList.add("drag");
    const move = (ev: PointerEvent) => {
      const r = side.getBoundingClientRect();
      const px = Math.min(Math.max(ev.clientY - r.top, 90), r.height - 96);
      layers.style.setProperty("--layers-h", `${px}px`);
    };
    const up = () => {
      split.classList.remove("drag");
      split.removeEventListener("pointermove", move);
      split.removeEventListener("pointerup", up);
      try {
        localStorage.setItem("ridgelifter.layersH", layers.style.getPropertyValue("--layers-h"));
      } catch {
        /* ignore */
      }
    };
    split.addEventListener("pointermove", move);
    split.addEventListener("pointerup", up);
  });
}

const REFRESH_EVERY_MS = 500; // v8 A2: while events keep coming (an agent editing), the document is read again at most this often
let refreshTimer = 0;
let lastRefresh = 0;
let pendingLayers: Set<string> | null = new Set(); // names the events since the last refresh touched; null = every layer
function scheduleRefresh(layers?: string[]): void {
  if (layers === undefined) pendingLayers = null;
  else if (pendingLayers !== null) layers.forEach((n) => pendingLayers!.add(n));
  if (refreshTimer) return;
  const wait = Math.max(30, lastRefresh + REFRESH_EVERY_MS - Date.now());
  refreshTimer = window.setTimeout(() => {
    refreshTimer = 0;
    lastRefresh = Date.now();
    const names = pendingLayers === null ? null : [...pendingLayers];
    pendingLayers = new Set();
    void refresh(names);
  }, wait);
}

function onEvent(e: EngineEvent): void {
  noteLiveVersion(e.version);
  if (e.type === "edit") window.setTimeout(() => void showChange(), 60);
  if (e.type === "hello") {
    scheduleRefresh();
    return;
  }
  const line = lineOf(e);
  if (line) {
    S.activity.push(line);
    if (S.activity.length > 300) S.activity.shift();
    changed("activity");
  }
  if (e.type === "edit" && e.entry) {
    // my own edits feed Ctrl+Z; an edit from anyone clears the redo stack
    if (e.entry.who === "user" && !e.entry.undoes) {
      S.undoStack.push(e.entry.id);
      S.redoStack = [];
    }
    for (const n of e.entry.layers) {
      const l = layerByName(n);
      if (l) flashLayer(l.id);
    }
  }
  if (e.type === "variants") void loadVariants();
  if (e.type === "proposal" || e.type === "edit") void refreshProposals();
  if (e.type === "project") scheduleRefresh();
  else if (e.type === "edit") scheduleRefresh(e.entry?.layers?.length ? e.entry.layers : undefined); // an edit that names no layer (a world setting) re-reads everything
}

function typing(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT");
}

window.addEventListener("keydown", (e) => {
  if (typing(e.target)) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    e.shiftKey ? void redoLast() : void undoLast();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
    e.preventDefault();
    void redoLast();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "m" && S.selVerts.length >= 2) {
    void mergeSelected(); // v5 2.3: with two or more vertices selected, M merges them (otherwise M is the measure tool)
    return;
  }
  if (k === "u" && S.selVerts.length >= 1) {
    void unmergeSelected();
    return;
  }
  if (k === "d" && e.shiftKey) {
    cancelDrawing();
    S.tool = "dunes"; // Shift+D: the Dunes tool (plain D is the Border tool)
    changed("tool");
    return;
  }
  if ((k === "g" || k === "c") && e.shiftKey) {
    cancelDrawing();
    S.tool = k === "g" ? "valley" : "cliff"; // Shift+G / Shift+C: Valley / Cliff (plain G is Ridge, C is Canyon)
    changed("tool");
    return;
  }
  if (k === "k" && e.shiftKey) {
    if (!contextShortcutOk("dunecrest")) return; // contextual: needs a Dunes layer selected
    cancelDrawing();
    S.tool = "dunecrest"; // Shift+K: trace a dune crest
    changed("tool");
    return;
  }
  if (k === "r" && e.shiftKey) {
    cancelDrawing();
    S.tool = "relief"; // Shift+R: the Relief tool (plain R is the River tool)
    changed("tool");
    return;
  }
  if (k === "f" && e.shiftKey) {
    cancelDrawing();
    S.tool = "freehand"; // Shift+F: Freehand (plain F fits the map in the window)
    changed("tool");
    return;
  }
  const only3D = S.layout === "3d"; // the map pane is hidden: the keys move the 3D camera instead
  if (k === "f") {
    if (!only3D) fitAll();
    if (is3DVisible()) resetPan3D();
    return;
  }
  if (["arrowleft", "arrowright", "arrowup", "arrowdown"].includes(k)) {
    const dir = k.slice(5) as "left" | "right" | "up" | "down";
    if (only3D ? nudge3D(dir) : nudgeView(dir)) e.preventDefault();
    return;
  }
  if (k === "+" || k === "=" || k === "-" || k === "_") {
    const dir = k === "+" || k === "=" ? 1 : -1;
    if (only3D) zoom3D(dir);
    else zoomView(dir);
    return;
  }
  const map: Record<string, typeof S.tool> = { v: "select", z: "zone", s: "spline", i: "island", m: "measure", h: "hill", r: "river", p: "path", c: "canyon", a: "paint", b: "brush", d: "partition", g: "ridge", t: "spot", l: "lock" };
  if (map[k]) {
    if (map[k] === "island" && S.project?.layers.some((l) => l.type === "island")) return;
    cancelDrawing();
    S.tool = map[k];
    changed("tool");
  } else if (k === "n") {
    S.snap = !S.snap;
    changed("snap");
  } else if (k === "escape") {
    cancelDrawing();
    S.tool = "select";
    S.selectedEdges = [];
    S.selectedNode = null;
    S.selVerts = [];
    S.multi = [];
    changed("tool", "selection");
  } else if (k === "delete" && S.selected) {
    void call("remove_layer", { layer: S.selected }).catch((err) => toast(String(err.message ?? err), "error"));
  }
});

async function boot(): Promise<void> {
  S.schema = await call<Schema>("schema");
  initErrorHandlers();
  void loadVersion();
  initToolbar();
  initLayers();
  initProps();
  initBottom();
  initMap(document.getElementById("map")!);
  initView3D();
  initRefUI();
  initFlying();
  initLagIndicator();
  initSplit();
  await refresh();
  void refreshProposals();
  onChange((what) => {
    if (what.has("proposals")) renderProposalBar();
  });
  connectEvents(onEvent, (up) => {
    S.connected = up;
    changed("conn");
    if (up) scheduleRefresh();
  });
  // hooks for the headless-browser tests (and for the agent's browser tools)
  (window as any).__ig = { S, coords, hooks, getMap, setDebugRaster, refresh, call, getJSON, badges, rasterReady: () => baseLayer !== null, deckJoins, markupFeatures: () => markupSrc.getFeatures().map((f) => ({ iid: f.get("iid"), kind: f.get("kind"), status: f.get("status") })), applyView };
  document.body.dataset.ready = "1";
}

boot().catch((e) => {
  document.body.dataset.ready = "error";
  toast(`could not start the editor: ${e?.message ?? e}`, "error", 60000);
});
