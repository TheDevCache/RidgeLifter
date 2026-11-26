import { call, getJSON } from "./api";
import { S, changed } from "./store";
import type { Geometry, HistoryEntry, Project, Warning } from "./types";

let running = false;
let again = false;
let ctl: AbortController | null = null;
let wantLayers: Set<string> | null = new Set(); // layers whose geometry to read again; null = all of them

/** Re-read the document and everything derived from it (v8 A2). `layers` are the names an edit touched: only their geometry is read again (null: every layer's).
 * A refresh asked for while one runs makes the running one stop (its answers would be out of date) and start again. */
export async function refresh(layers?: string[] | null): Promise<void> {
  if (layers === undefined || layers === null) wantLayers = null;
  else if (wantLayers !== null) layers.forEach((n) => wantLayers!.add(n));
  if (running) {
    again = true;
    ctl?.abort(new DOMException("superseded", "AbortError"));
    return;
  }
  running = true;
  try {
    do {
      again = false;
      const names = wantLayers;
      wantLayers = new Set();
      ctl = new AbortController();
      const signal = ctl.signal;
      try {
        const [p, warns, hist] = await Promise.all([
          getJSON<{ version: number; path: string | null; unsaved: boolean; project: Project }>("/api/project", signal),
          call<Warning[]>("check", { kinds: ["warnings"] }, "user", signal),
          call<HistoryEntry[]>("history", { limit: 80 }, "user", signal),
        ]);
        S.geometry = await geometryFor(p.project, names, signal);
        S.project = p.project;
        S.version = p.version;
        S.path = p.path;
        S.unsaved = p.unsaved;
        S.warnings = warns;
        S.history = hist;
        if (S.selected && !p.project.layers.some((l) => l.id === S.selected)) {
          S.selected = null;
          S.selectedEdges = [];
        }
        changed("project", "geometry", "warnings", "history");
      } catch (e) {
        if ((e as Error)?.name !== "AbortError") throw e;
        // superseded by a newer request: its layers join this round's, and the loop goes round again
        if (names === null) wantLayers = null;
        else if (wantLayers !== null) names.forEach((n) => wantLayers!.add(n));
        again = true;
      }
    } while (again);
  } finally {
    running = false;
  }
}

const SHAPES_FOR_OTHERS = new Set(["island", "partition", "base", "land"]); // other layers' outlines can be cut by these: an edit to one re-reads everything
const MANY = 8; // more touched layers than this: one call for all is cheaper than one each

/** The geometry of every layer, reading again only the named ones when the layer list itself did not change. */
async function geometryFor(project: Project, names: Set<string> | null, signal: AbortSignal): Promise<Geometry[]> {
  const old = S.geometry;
  const same = old.length > 0 && S.project !== null && S.project.layers.length === project.layers.length && S.project.layers.every((l, i) => l.id === project.layers[i].id);
  if (names === null || !same || names.size === 0 || names.size > MANY) {
    if (names !== null && names.size === 0 && same) return old; // nothing named, nothing moved (e.g. a status line)
    return call<Geometry[]>("layer_geometry", {}, "user", signal);
  }
  const byName = new Map(project.layers.map((l) => [l.name, l]));
  const ids = new Set<string>();
  for (const n of names) {
    const lay = byName.get(n);
    const id = lay?.id;
    if (!lay || !id || SHAPES_FOR_OTHERS.has(lay.type)) return call<Geometry[]>("layer_geometry", {}, "user", signal); // renamed or removed: read all
    ids.add(id);
  }
  const fresh = new Map<string, Geometry[]>();
  await Promise.all([...ids].map(async (id) => fresh.set(id, await call<Geometry[]>("layer_geometry", { layer: id }, "user", signal))));
  for (const id of ids) if ((fresh.get(id)?.length ?? 0) > 0 && !old.some((g) => g.id === id)) return call<Geometry[]>("layer_geometry", {}, "user", signal); // a layer that was not drawn before: its place in the order is the engine's
  return old.flatMap((g) => (ids.has(g.id) ? (fresh.get(g.id) ?? []) : [g]));
}
