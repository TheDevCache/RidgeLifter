import { showHelp } from "./help";
import { call, ApiError } from "./api";
import { clear, h, modal, toast } from "./dom";
import { cancelDrawing, fitAll, getMap } from "./map";
import { setCamera } from "./view3d";
import type { SavedView } from "./types";
import { S, changed, onChange } from "./store";
import { fileMenu, initFileKeys } from "./filemenu";
import { initMenus } from "./menus";
import { addMenu, contextGroup, toolStillOffered } from "./toolbar_ctx";
import { TOOLS } from "./tooldefs";

const GLOBAL = TOOLS.filter((t) => t.id === "select" || t.id === "measure" || t.id === "lock");
const selectedType = (): string | undefined => S.project?.layers.find((l) => l.id === S.selected)?.type;

const root = () => document.getElementById("toolbar")!;

export async function undoLast(): Promise<void> {
  const id = S.undoStack.pop();
  if (!id) return toast("nothing of yours left to undo", "info", 2500);
  try {
    const r = await call<{ entry?: { id: string } }>("history", { action: "undo", id });
    if (r.entry) S.redoStack.push(r.entry.id);
  } catch (e) {
    S.undoStack.push(id);
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

export async function redoLast(): Promise<void> {
  const id = S.redoStack.pop();
  if (!id) return toast("nothing to redo", "info", 2500);
  try {
    const r = await call<{ entry?: { id: string } }>("history", { action: "undo", id }); // undoing an undo is a redo
    if (r.entry) S.undoStack.push(r.entry.id);
  } catch (e) {
    S.redoStack.push(id);
    toast(e instanceof ApiError ? e.message : String(e), "error", 9000);
  }
}

const VIEWS_NONE = "__views";

function currentRegion(): number[] | null {
  const m = getMap();
  const size = m?.getSize();
  if (!m || !size) return null;
  const e = m.getView().calculateExtent(size);
  const ext = (S.project!.world.resolution - 1) * S.project!.world.metres_per_pixel;
  const r = [Math.max(0, e[0]), Math.max(0, e[1]), Math.min(ext, e[2]), Math.min(ext, e[3])];
  return r[2] - r[0] >= ext * 0.995 && r[3] - r[1] >= ext * 0.995 ? null : r;
}

async function saveView(): Promise<void> {
  const three = S.layout === "3d";
  const v = await modal("Save view", [
    { name: "name", label: "Name", value: three ? "3D view" : "2D view" },
    { name: "layers", label: "Layers", type: "select", options: ["as they are visible now", "always the current ones"], value: "as they are visible now" },
    { name: "notes", label: "Notes", value: "" },
  ], "Save");
  if (!v || !v.name.trim()) return;
  const visible = (S.project?.layers ?? []).filter((l) => l.type !== "markup" && l.visible).map((l) => l.id);
  const args: Record<string, unknown> & { name: string } = {
    name: v.name.trim(), kind: three ? "3d" : "2d", view: S.view, final: S.final, colour: S.colour3d, notes: v.notes,
    layers: v.layers.startsWith("as they") ? visible : null,
    overlays: { grid: S.grid, ghost: S.ghost },
    ...S.cam3d,
  };
  if (!three) {
    const r = currentRegion();
    if (r) { args.region = r; args.space = "m"; }
  }
  try {
    const { name: viewName, ...viewArgs } = args;
    await call("views", { action: "save", name: viewName, args: viewArgs });
    toast(`saved view "${v.name.trim()}"`, "info", 2500);
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 8000);
  }
}

export async function applyView(v: SavedView): Promise<void> {
  const layers = S.project?.layers ?? [];
  if (v.layers) {
    const want = new Set(v.layers);
    const ops = layers
      .filter((l) => l.type !== "markup" && l.visible !== want.has(l.id))
      .map((l) => ({ tool: "update_layer", args: { layer: l.id, changes: { visible: want.has(l.id) } } }));
    if (ops.length) {
      try {
        await call("batch", { ops, reason: `applied view "${v.name}" (layer visibility)` });
        toast(`view "${v.name}" changed layer visibility (one undoable step)`, "info", 3500);
      } catch (e) {
        toast(e instanceof ApiError ? e.message : String(e), "error", 8000);
      }
    }
  }
  S.view = (["hillshade", "height", "surface", "overlap", "winner"].includes(v.view) ? v.view : "hillshade") as typeof S.view;
  S.final = v.final;
  S.grid = v.overlays.grid;
  S.ghost = v.overlays.ghost ?? "build";
  changed("view3d");
  S.colour3d = v.colour;
  if (v.kind === "3d") {
    S.layout = S.layout === "split" ? "split" : "3d";
    setCamera(v.camera);
  } else {
    if (S.layout === "3d") S.layout = "2d";
    const m = getMap();
    if (m) {
      const ext = (S.project!.world.resolution - 1) * S.project!.world.metres_per_pixel;
      const r = v.region_m ?? [0, 0, ext, ext];
      m.getView().fit(r, { padding: [20, 20, 20, 20], duration: 0 });
    }
  }
  changed("view", "final", "view3d", "layout");
}

async function onViewsMenu(sel: HTMLSelectElement): Promise<void> {
  const val = sel.value;
  sel.value = VIEWS_NONE;
  if (val === "__save") return saveView();
  if (val === "__delete") {
    const views = S.project?.views ?? [];
    if (!views.length) return toast("no saved views", "info", 2000);
    const d = await modal("Delete a view", [{ name: "name", label: "View", type: "select", options: views.map((v) => v.name), value: views[0].name }], "Delete");
    if (d) await call("views", { action: "delete", name: d.name }).catch((e) => toast(String(e.message ?? e), "error"));
    return;
  }
  const v = S.project?.views.find((x) => x.id === val);
  if (v) await applyView(v);
}

function render(): void {
  const el = root();
  clear(el);
  el.append(
    h("div", { class: "brand" }, "RidgeLifter", h("span", { class: "pname", title: S.unsaved ? "unsaved changes (an autosave is kept and comes back after a restart)" : "" }, (S.project?.meta.name ? String(S.project.meta.name) : "") + (S.unsaved ? " \u25CF" : ""))),
    fileMenu(render),
    addMenu(render),
    contextGroup(),
    h("div", { class: "grp tools", title: "tools that apply to every view" },
      ...GLOBAL.map((t) => h("button", { class: S.tool === t.id ? "on" : "", title: t.title, "data-tool": t.id, onclick: () => { cancelDrawing(); S.tool = t.id; changed("tool"); } }, t.label)),
    ),
    ...(S.tool === "paint" || S.tool === "brush" || selectedType() === "paint" ? [h("div", { class: "grp" },
      h("select", { id: "psurface", title: "the surface to paint", onchange: (e: Event) => { S.paintSurface = (e.target as HTMLSelectElement).value; changed("paintsurface"); } },
        ...(S.schema?.paint.surfaces ?? []).map((v) => h("option", { value: v, selected: S.paintSurface === v }, v)),
      ),
      S.tool === "brush" ? h("label", { class: "chk", title: "brush radius in metres" }, "r", h("input", { type: "number", id: "brushr", value: String(S.brush.radius_m), style: { width: "64px" }, onchange: (e: Event) => { S.brush.radius_m = Math.max(1, Number((e.target as HTMLInputElement).value) || 60); } })) : null,
    )] : []),
    h("div", { class: "grp" },
      h("button", { id: "snap", class: S.snap ? "on" : "", title: "snap to other zones' vertices and edges while drawing and moving (N). Notes never snap", onclick: () => { S.snap = !S.snap; changed("snap"); } }, "Snap"),
      h("select", { id: "viewsel", title: "what the map picture shows", onchange: (e: Event) => { S.view = (e.target as HTMLSelectElement).value as typeof S.view; changed("view"); } },
        ...(["hillshade", "height", "surface", "overlap", "winner"] as const).map((v) => h("option", { value: v, selected: S.view === v }, v)),
      ),
      h("button", { id: "finalbtn", class: S.final ? "on" : "", title: "show the FINISHED result: detail noise, erosion, lakes and river water (a couple of seconds after each edit)", onclick: () => { S.final = !S.final; changed("view", "final"); } }, "Finished"),
      h("button", { title: "show the whole map (F)", onclick: fitAll }, "Fit"),
      h("button", { id: "helpbtn", title: "the mouse and keyboard controls", onclick: showHelp }, "?"),
      h("select", { id: "labelsel", title: "which names and notes the map writes: all (where there is room), only the selected layer's, or none. Pointing at a note shows it in full", onchange: (e: Event) => { S.labels = (e.target as HTMLSelectElement).value as typeof S.labels; changed("labels"); } },
        ...(["all", "selected", "none"] as const).map((v) => h("option", { value: v, selected: S.labels === v }, `Labels: ${v}`)),
      ),
    ),
    h("div", { class: "grp" },
      ...(["2d", "split", "3d"] as const).map((m) => h("button", { id: `layout${m}`, class: S.layout === m ? "on" : "", title: m === "2d" ? "the map only" : m === "3d" ? "the 3D view only" : "map and 3D side by side", onclick: () => { S.layout = m; changed("layout"); } }, m === "2d" ? "2D" : m === "3d" ? "3D" : "Split")),
      h("select", { id: "viewsmenu", title: "saved views: pick one to go to it", onchange: (e: Event) => void onViewsMenu(e.target as HTMLSelectElement) },
        h("option", { value: VIEWS_NONE }, `Views (${S.project?.views.length ?? 0})`),
        ...(S.project?.views ?? []).map((v) => h("option", { value: v.id }, `${v.kind === "3d" ? "▣" : "▭"} ${v.name}`)),
        h("option", { value: "__save" }, "＋ Save current view…"),
        h("option", { value: "__delete" }, "✕ Delete a view…"),
      ),
    ),
    h("div", { class: "grp" },
      h("button", { id: "undo", title: "undo my last edit (Ctrl+Z)", onclick: undoLast }, "Undo"),
      h("button", { id: "redo", title: "redo (Ctrl+Y)", onclick: redoLast }, "Redo"),
    ),
    h("div", { class: `conn ${S.connected ? "up" : "down"}`, title: S.connected ? "live link to the engine" : "reconnecting…" }, S.connected ? "● live" : "○ offline", h("span", { class: "ver" }, ` v${S.version}`)),
  );
}

export function initToolbar(): void {
  initFileKeys();
  initMenus();
  onChange((what) => {
    if ((what.has("selection") || what.has("project")) && S.tool !== "select" && !toolStillOffered(S.tool)) {
      S.tool = "select"; // the layer the tool was working on is no longer selected
      changed("tool");
    }
    if (what.has("tool") || what.has("selection") || what.has("markupcolour") || what.has("snap") || what.has("view") || what.has("final") || what.has("conn") || what.has("project") || what.has("layout")) render();
  });
  render();
}

