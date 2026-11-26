/** The File menu (v7 E14): New, Open, Open recent, Save, Save as, Revert, Import, Export, and the Ctrl+S / Ctrl+Shift+S / Ctrl+O keys.
 *  Ctrl+N is not taken: the browser keeps it, so New is menu-only. */
import { call, ApiError, getJSON, pickPath, postJSON } from "./api";
import { h, modal, toast } from "./dom";
import { refresh } from "./refresh";
import { uploadReference } from "./refui";
import { isOpen, toggleMenu, closeMenus } from "./menus";
import { S, changed } from "./store";

let exporting: string | null = null;
let rerender: () => void = () => {};

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : String((e as Error)?.message ?? e));

/** The last project files opened or saved: [{path, name}], kept by the engine (the system dialog gave them). */
let recents: { path: string; name: string }[] = [];

async function loadRecents(): Promise<void> {
  try {
    recents = await getJSON<{ path: string; name: string }[]>("/api/recent");
  } catch {
    recents = []; // the list is a convenience only
  }
}

async function remember(path: string): Promise<void> {
  try {
    await postJSON("/api/recent", { path });
  } catch {
    /* convenience only */
  }
  await loadRecents();
  rerender();
}

function reset(): void {
  S.selected = null;
  S.undoStack = [];
  S.redoStack = [];
}

/** New, Open and Revert replace the document: ask first when there are edits since the last save. */
async function discardOk(what: string): Promise<boolean> {
  if (!S.unsaved) return true;
  return (await modal(`${what}: discard unsaved changes?`, [], "Discard")) !== null;
}

export async function saveProject(asNew: boolean): Promise<void> {
  try {
    if (!asNew && S.path) {
      const r = await call<{ saved_to: string }>("project", { action: "save" });
      void remember(r.saved_to);
      toast(`saved ${r.saved_to}`, "info", 2500);
      return;
    }
    const start = S.project?.meta.name ? String(S.project.meta.name) : "my_island";
    const path = await pickPath("save", "project", "Save project as", `${start}.rl.json`); // the Windows Save dialog asks before replacing a file
    if (!path) return;
    const r = await call<{ saved_to: string }>("project", { action: "save", args: { path, overwrite: true } });
    void remember(r.saved_to);
    toast(`saved ${r.saved_to}`, "info", 3000);
    await refresh();
  } catch (e) {
    toast(msg(e), "error", 8000);
  }
}

async function openPath(path: string): Promise<void> {
  try {
    await call("project", { action: "open", args: { path } });
    void remember(path);
    reset();
  } catch (e) {
    toast(msg(e), "error", 8000);
  }
}

async function openProject(): Promise<void> {
  if (!(await discardOk("Open"))) return;
  try {
    const path = await pickPath("open", "project", "Open project");
    if (path) await openPath(path);
  } catch (e) {
    toast(msg(e), "error", 8000);
  }
}

async function revert(): Promise<void> {
  if (!S.path) return toast("this project has not been saved yet: nothing to go back to", "info", 3500);
  if (!(await discardOk("Revert to saved"))) return;
  await openPath(S.path);
}

async function newProject(): Promise<void> {
  if (!(await discardOk("New"))) return;
  const v = await modal("New project", [
    { name: "name", label: "Name", value: "untitled" },
    { name: "resolution", label: "Resolution", type: "select", options: ["513", "1009", "2017", "4033"], value: "1009" },
    { name: "mpp", label: "Metres per pixel", type: "number", value: "12" },
    { name: "preset", label: "Start from", type: "select", options: ["island", "inland"], value: "island" },
  ], "Create");
  if (!v) return;
  try {
    await call("project", { action: "new", args: { resolution: Number(v.resolution), metres_per_pixel: Number(v.mpp), name: v.name, preset: v.preset } });
    reset();
  } catch (e) {
    toast(msg(e), "error", 8000);
  }
}

// ---- import: a guide mesh and a reference picture (the v2 formats are not read any more)
async function importMesh(): Promise<void> {
  try {
    const path = await pickPath("open", "mesh", "Import a guide mesh or heightmap");
    if (!path) return;
    const name = path.replace(/^.*[\\/]/, "").replace(/\.[^.]*$/, "");
    const r = await call<{ layer?: string }>("add_layer", { type: "mesh", name, props: { path }, reason: "imported a guide mesh (File menu)" });
    if (r.layer) {
      S.selected = r.layer;
      changed("selection");
    }
    toast(`imported ${path}`, "info", 3000);
  } catch (e) {
    toast(msg(e), "error", 9000);
  }
}

function importPicture(): void {
  const inp = h("input", { type: "file", accept: "image/*", style: { display: "none" } });
  inp.addEventListener("change", () => {
    const f = inp.files?.[0];
    if (f) void uploadReference(f);
    inp.remove();
  });
  document.body.append(inp);
  inp.click();
}

// ---- export: heightmap, masks, metadata and the chosen extras to a folder under the generator folder
export async function exportProject(): Promise<void> {
  if (exporting) return toast("an export is already running", "info", 2500);
  const w = S.project!.world;
  const cur = String(w.resolution);
  const v = await modal("Export the island (more folders to export into: list them in export_dirs.txt)", [
    { name: "resolution", label: "Resolution (the current map is " + cur + "; 4033 for the final bake, about a minute or two)", type: "select", options: [...new Set([cur, "1009", "2017", "4033"])], value: cur },
    { name: "formats", label: "Extra heightmap files (any of r16, tiff32, obj; separate with commas)", value: "" },
    { name: "tile", label: "Tile size in samples (empty = one piece; 1009 on a 4033 map gives 4 x 4)", value: "" },
    { name: "maps", label: "Maps for a texturing tool (any of splat, curvature, wetness)", value: "" },
    { name: "datum", label: "Heights are measured from (sea, lowest, or a height in metres)", value: "sea" },
    { name: "lines", label: "Export roads, paths and rivers as lines (kinds: river, canyon, path, valley, cliff, ridge; separate with commas; empty = none)", value: "" },
  ], "Export");
  if (!v) return;
  const folder = await pickPath("folder", "any", "Choose the folder to export into");
  if (!folder) return;
  const list = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);
  const res = Number(v.resolution);
  const args: Record<string, unknown> = { out_dir: folder, resolution: res === w.resolution ? null : res, background: true };
  if (list(v.formats).length) args.formats = list(v.formats);
  if (list(v.maps).length) args.maps = list(v.maps);
  if (v.tile.trim()) args.tile_size = Number(v.tile);
  const dat = v.datum.trim().toLowerCase();
  if (dat && dat !== "sea") args.datum = dat === "lowest" ? "lowest" : Number(dat);
  if (list(v.lines).length) args.lines = list(v.lines);
  exporting = "starting";
  rerender();
  try {
    const job = await call<{ job: string }>("export", args);
    for (;;) {
      await new Promise((r) => setTimeout(r, 800));
      const st = await call<{ state: string; progress: number; stage: string; error?: string; result?: { exported_to: string; files: string[]; warnings: string[]; seconds: number } }>("job", { action: "status", id: job.job });
      if (st.state === "done") {
        const r = st.result!;
        toast(`exported ${r.files.length} files to ${r.exported_to} (${r.seconds} s)${r.warnings.length ? "; warnings: " + r.warnings.join(", ") : ""}`, "info", 15000);
        break;
      }
      if (st.state === "failed" || st.state === "cancelled") {
        toast(`export ${st.state}${st.error ? ": " + st.error : ""}`, "error", 12000);
        break;
      }
      exporting = `${Math.round((st.progress ?? 0) * 100)}% ${st.stage ?? ""}`.trim();
      rerender();
    }
  } catch (e) {
    toast(msg(e), "error", 12000);
  } finally {
    exporting = null;
    rerender();
  }
}

// ---- the dropdown
function item(label: string, run: () => void | Promise<void>, opts: { key?: string; disabled?: boolean; title?: string } = {}): HTMLElement {
  return h("button", {
    class: "fm-item", disabled: !!opts.disabled, title: opts.title ?? "",
    onclick: () => { closeMenus(); void run(); },
  }, h("span", {}, label), opts.key ? h("span", { class: "fm-key" }, opts.key) : null);
}

export function fileMenu(onRerender: () => void): HTMLElement {
  rerender = onRerender;
  const rec = recents;
  const panel = h("div", { class: "fm-panel", id: "filemenu-panel" },
    item("New…", newProject, { title: "start an empty project (Ctrl+N belongs to the browser, so New has no key)" }),
    item("Open…", openProject, { key: "Ctrl+O" }),
    h("div", { class: "fm-head" }, "Open recent"),
    ...(rec.length ? rec.map((r) => item(r.name, async () => { if (await discardOk("Open")) await openPath(r.path); }, { title: r.path })) : [h("div", { class: "fm-none" }, "nothing opened yet")]),
    h("div", { class: "fm-sep" }),
    item("Save", () => saveProject(false), { key: "Ctrl+S" }),
    item("Save as…", () => saveProject(true), { key: "Ctrl+Shift+S" }),
    item("Revert to saved", revert, { disabled: !S.path, title: "reload the saved file, dropping the edits since" }),
    h("div", { class: "fm-sep" }),
    h("div", { class: "fm-head" }, "Import"),
    item("Guide mesh…", importMesh),
    item("Reference picture…", importPicture),
    h("div", { class: "fm-sep" }),
    item("Export…", exportProject, { disabled: exporting !== null || !S.project, title: "write the finished island for the game engine to a folder" }),
  );
  return h("div", { class: "fm" },
    h("button", { id: "filebtn", class: isOpen("file") || exporting ? "on" : "", onclick: (e: Event) => { e.stopPropagation(); toggleMenu("file", rerender); } }, exporting ? `File ▾  (exporting ${exporting})` : "File ▾"),
    isOpen("file") ? panel : null,
  );
}

export function initFileKeys(): void {
  void loadRecents();
  window.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "s") {
      e.preventDefault(); // the browser would save the page
      void saveProject(e.shiftKey);
    } else if (k === "o" && !e.shiftKey) {
      e.preventDefault();
      void openProject();
    }
  });
}
