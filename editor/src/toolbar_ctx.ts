/** The Add menu and the contextual tool group of the top bar (v7 E15).
 *
 *  The mapping from tools to layer types is NOT here: every layer-type module declares `tools` (act on a selected layer of the type), `creates` (start a new one) and
 *  `group` (its heading in Add), and the engine serves them as `schema.layer_tools`. A new layer type gets its toolbar by declaring them. This file only turns that
 *  into buttons: global buttons stay in toolbar.ts, creation tools sit in Add ▾, the tools for the selected layer follow it, and tools for other types are hidden. */
import { cancelDrawing } from "./map";
import { MARKUP_TOOLS, markupTargetLayer } from "./markupmap";
import { addNotesLayer } from "./layers";
import { h, toast } from "./dom";
import { isOpen, toggleMenu } from "./menus";
import { paletteButton } from "./palette";
import { pickPictureFile } from "./refui";
import { S, changed, layerById, type Tool } from "./store";
import { TOOLS } from "./tooldefs";
import type { Layer } from "./types";

const GROUPS = ["Terrain", "Water and ways", "Surface", "Structure", "Notes"];
const LAST_KEY = "ridgelifter.lastAdd";
const ACTIONS: Record<string, { label: string; title: string; run: () => void }> = {
  "act:notes_layer": { label: "Notes layer", title: "add another notes layer and select it (the pen, line, arrow, area, text and eraser draw on the selected notes layer)", run: () => void addNotesLayer() },
  "act:reference_image": { label: "Reference image", title: "add a picture (photo, painting, sketch) to match against the map", run: () => pickPictureFile() },
};

type Def = { label: string; title: string; key?: string };

function def(id: string): Def | undefined {
  const t = TOOLS.find((x) => x.id === id);
  if (t) return t;
  const m = MARKUP_TOOLS.find((x) => x.id === id);
  if (m) return m;
  return ACTIONS[id];
}

const typeInfo = (type: string) => S.schema?.layer_tools?.[type];
const hasIsland = (): boolean => !!S.project?.layers.some((l) => l.type === "island");
const typeLabel = (type: string): string => type.charAt(0).toUpperCase() + type.slice(1);

function start(id: string): void {
  if (id.startsWith("act:")) {
    ACTIONS[id]?.run();
  } else {
    cancelDrawing();
    S.tool = id as Tool;
    changed("tool");
  }
  if (!id.startsWith("ui:")) {
    try {
      localStorage.setItem(LAST_KEY, id);
    } catch {
      /* viewer preference only */
    }
  }
}

function lastUsed(): string | null {
  try {
    return localStorage.getItem(LAST_KEY);
  } catch {
    return null;
  }
}

/** Every creation tool by Add-menu group, in the order of the toolbar's tool list. */
function addGroups(): { group: string; ids: string[] }[] {
  const lt = S.schema?.layer_tools ?? {};
  const order = (id: string) => (id.startsWith("act:") ? 1000 : TOOLS.findIndex((t) => t.id === id) >= 0 ? TOOLS.findIndex((t) => t.id === id) : 500 + MARKUP_TOOLS.findIndex((t) => t.id === id));
  const by = new Map<string, Set<string>>();
  for (const info of Object.values(lt)) {
    for (const id of info.creates) {
      if (id === "island" && hasIsland()) continue; // only while there is none
      if (!by.has(info.group)) by.set(info.group, new Set());
      by.get(info.group)!.add(id);
    }
  }
  return [...by.keys()]
    .sort((a, b) => (GROUPS.indexOf(a) + 1 || 99) - (GROUPS.indexOf(b) + 1 || 99))
    .map((group) => ({ group, ids: [...by.get(group)!].sort((a, b) => order(a) - order(b)) }));
}

function isCreation(id: string): boolean {
  return addGroups().some((g) => g.ids.includes(id));
}

export function addMenu(rerender: () => void): HTMLElement {
  const entry = (id: string) => {
    const d = def(id);
    return d ? h("button", { class: "fm-item", title: d.title, "data-tool": id, onclick: () => start(id) }, h("span", {}, d.label), d.key ? h("span", { class: "fm-key" }, d.key) : null) : null;
  };
  const last = lastUsed();
  const panel = h("div", { class: "fm-panel", id: "addmenu-panel" },
    ...(last && def(last) && addGroups().some((g) => g.ids.includes(last)) ? [h("div", { class: "fm-head" }, "Last used"), entry(last)!, h("div", { class: "fm-sep" })] : []),
    ...addGroups().flatMap((g) => [h("div", { class: "fm-head" }, g.group), ...g.ids.map(entry)]),
  );
  const active = isCreation(S.tool) ? def(S.tool) : undefined;
  return h("div", { class: "fm" },
    h("button", { id: "addbtn", class: isOpen("add") || active ? "on" : "", title: "start a new layer: pick what to draw", onclick: (e: Event) => { e.stopPropagation(); toggleMenu("add", rerender); } }, active ? `Add ▾  · ${active.label}` : "Add ▾"),
    isOpen("add") ? panel : null,
  );
}

function selectedLayer(): Layer | undefined {
  return layerById(S.selected);
}

/** The tools that act on the selected layer, headed with its name and type. Hidden, not greyed: other types' tools do not appear. */
export function contextGroup(): HTMLElement {
  const l = selectedLayer();
  const info = l ? typeInfo(l.type) : undefined;
  if (!l || !info) return h("div", { class: "grp ctx hint" }, h("span", { class: "dim" }, "Select a layer to see its tools, or use Add ▾"));
  const ids = info.tools.filter((id) => (id.startsWith("mk_") ? markupTargetLayer() !== null : true));
  const buttons = ids.map((id) => {
    if (id === "ui:palette") return h("span", { id: "mkcolour" }, paletteButton(S.markupColour, (c) => { S.markupColour = c; changed("markupcolour"); }, "colour of the next markup stroke (each stroke keeps its own): click for the presets"));
    if (id.startsWith("ui:")) return null; // the surface picker and brush radius are shown by toolbar.ts beside the paint tools
    const d = def(id);
    return d ? h("button", { class: S.tool === id ? "on" : "", title: d.title, "data-tool": id, onclick: () => start(id) }, d.label) : null;
  });
  return h("div", { class: "grp ctx", "data-for": l.id },
    h("span", { class: "dim", title: "the tools that act on the selected layer" }, `Tools for: ${l.name} (${typeLabel(l.type)})`),
    ...buttons,
  );
}

/** A contextual-only tool (it creates nothing) that the selected layer does not offer is dropped back to Select. */
export function toolStillOffered(tool: string): boolean {
  if (tool === "select" || tool === "measure" || tool === "lock" || isCreation(tool)) return true;
  const l = selectedLayer();
  const info = l ? typeInfo(l.type) : undefined;
  if (!info || !info.tools.includes(tool)) return false;
  return !tool.startsWith("mk_") || markupTargetLayer() !== null;
}

/** The layer type a contextual-only shortcut needs, or null when the tool is not contextual-only. */
export function neededType(tool: string): string | null {
  if (isCreation(tool)) return null;
  for (const [type, info] of Object.entries(S.schema?.layer_tools ?? {})) if (info.tools.includes(tool)) return type;
  return null;
}

/** A contextual shortcut: true when the tool may start now; otherwise a toast names the layer type it needs ("Dune crest needs a Dunes layer selected"). */
export function contextShortcutOk(tool: string): boolean {
  if (toolStillOffered(tool)) return true;
  const need = neededType(tool);
  toast(`${def(tool)?.label ?? tool} needs a ${need ? typeLabel(need) : "matching"} layer selected`, "info", 3500);
  return false;
}
