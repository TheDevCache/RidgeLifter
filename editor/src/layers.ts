import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { clear, h, modal, toast } from "./dom";
import { refresh } from "./refresh";
import { pickPictureFile } from "./refui";
import { S, changed, colourOf, layerById, onChange } from "./store";
import { paletteButton } from "./palette";
import { groupOpacity, setGroupOpacity, syncMarkup } from "./markupmap";
import type { Layer } from "./types";

const root = () => document.getElementById("layers")!;

async function act<K extends ToolName>(tool: K, args: ToolArgs[K]): Promise<boolean> {
  try {
    await call(tool, args);
    return true;
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
    return false;
  }
}

function icon(l: Layer): string {
  if (l.type === "hill") return "▲";
  if (l.type === "network") return l.kind === "river" ? "≈" : l.kind === "canyon" ? "⌄" : "⋯";
  if (l.type === "paint") return "▨";
  if (l.type === "partition") return "╬";
  if (l.type === "ridge") return "⛰";
  if (l.type === "line") return l.kind === "cliff" ? "⌐" : "⌄";
  if (l.type === "spots") return "◎";
  if (l.type === "base") return "▦";
  if (l.type === "land") return "▲";
  if (l.type === "dunes") return "∿";
  if (l.type === "relief") return "⛰";
  if (l.type === "shore") return "🏖";
  if (l.type === "mesh") return "▦";
  if (l.type === "deck") return "⛩";
  if (l.type === "reference") return "🖼";
  if (l.type === "markup") return l.purpose === "pins" ? "📍" : "✎";
  return l.type === "island" ? "◍" : l.op === "flatten" ? "▭" : l.op === "inset" ? "▽" : l.op === "mask_only" ? "◌" : "△";
}

type Tab = "terrain" | "markup";
/** Terrain layers change the ground; markup (notes, proposals, pins) and references never do. */
const tabOf = (l: Layer): Tab => (l.type === "markup" || l.type === "reference" ? "markup" : "terrain");

const OPEN_KEY = "ridgelifter.groupOpen";
function groupOpen(tab: Tab, g: string): boolean {
  try {
    const v = JSON.parse(localStorage.getItem(OPEN_KEY) || "{}")[`${tab}/${g}`];
    return v !== false; // groups start open
  } catch {
    return true;
  }
}
function setGroupOpen(tab: Tab, g: string, open: boolean): void {
  try {
    const o = JSON.parse(localStorage.getItem(OPEN_KEY) || "{}");
    o[`${tab}/${g}`] = open;
    localStorage.setItem(OPEN_KEY, JSON.stringify(o));
  } catch {
    /* viewer preference only: fine to lose */
  }
}

let dragId: string | null = null;

function row(l: Layer, warnCount: number): HTMLElement {
  const sel = l.id === S.selected;
  const picked = S.multi.length > 1 && S.multi.includes(l.id);
  const r = h("div", { class: `lrow${sel ? " sel" : ""}${picked ? " msel" : ""}${l.visible ? "" : " off"}${l.group ? " ingroup" : ""}`, draggable: l.type !== "island", "data-id": l.id });
  const isMk = l.type === "markup";
  r.append(
    // a markup layer's swatch IS its colour picker: the default colour of new strokes (B2: the swatch shows the layer colour)
    isMk
      ? paletteButton(String(l.colour), (c) => void act("update_layer", { layer: l.id, changes: { colour: c } }), "default colour for new strokes on this layer: click for the presets")
      : h("span", { class: "swatch", style: { background: colourOf(l.id) } }),
    h("button", { class: l.visible ? "ib eye" : "ib eye hidden", title: l.visible ? "hide" : "show", onclick: (e: Event) => { e.stopPropagation(); act("update_layer", { layer: l.id, changes: { visible: !l.visible } }); } }, "👁"),
    ...(isMk ? [] : [h("button", { class: "ib", title: l.locked ? "unlock" : "lock", onclick: (e: Event) => { e.stopPropagation(); act("update_layer", { layer: l.id, changes: { locked: !l.locked } }); } }, l.locked ? "🔒" : "🔓")]),
    h("span", { class: "licon", title: l.type }, icon(l)),
    h("span", { class: "lname", ondblclick: () => rename(l) }, l.name),
  );
  if (isMk) {
    r.append(
      h("input", { type: "range", class: "opslider", min: "0", max: "1", step: "0.05", value: String(l.opacity ?? 1), title: `opacity ${Math.round(((l.opacity as number) ?? 1) * 100)}%`, onclick: (e: Event) => e.stopPropagation(), onchange: (e: Event) => void act("update_layer", { layer: l.id, changes: { opacity: Number((e.target as HTMLInputElement).value) } }) }),
      h("button", { class: `ib tg${l.hide_done ? " on" : ""}`, title: l.hide_done ? "finished items are hidden: click to show them" : "hide finished items", onclick: (e: Event) => { e.stopPropagation(); void act("update_layer", { layer: l.id, changes: { hide_done: !l.hide_done } }); } }, "✓"),
      h("button", { class: `ib tg${l.in_renders === false ? "" : " on"}`, title: l.in_renders === false ? "not drawn in renders: click to include" : "drawn in renders: click to leave out", onclick: (e: Event) => { e.stopPropagation(); void act("update_layer", { layer: l.id, changes: { in_renders: l.in_renders === false } }); } }, "R"),
    );
  }
  if (warnCount) r.append(h("span", { class: "badge", title: `${warnCount} warning(s)` }, String(warnCount)));
  r.addEventListener("click", (e) => {
    // v5 2.2: Ctrl-click adds or removes a layer, Shift-click picks the range from the last one clicked
    if (e.ctrlKey || e.metaKey) {
      const cur = S.multi.length ? S.multi : S.selected ? [S.selected] : [];
      S.multi = cur.includes(l.id) ? cur.filter((x) => x !== l.id) : [...cur, l.id];
      if (S.multi.length) S.selected = S.multi.includes(l.id) ? l.id : S.multi[S.multi.length - 1];
      S.selectedEdges = [];
      changed("selection");
      return;
    }
    if (e.shiftKey && S.selected) {
      const order = [...S.project!.layers].reverse().filter((x) => tabOf(x) === S.layerTab).map((x) => x.id);
      const a = order.indexOf(S.selected);
      const b = order.indexOf(l.id);
      if (a >= 0 && b >= 0) {
        S.multi = order.slice(Math.min(a, b), Math.max(a, b) + 1);
        S.selectedEdges = [];
        changed("selection");
        return;
      }
    }
    S.multi = [];
    S.selected = l.id;
    S.selectedEdges = [];
    changed("selection");
  });
  // drag to reorder: reordering changes composition and the preview follows live
  r.addEventListener("dragstart", (e) => {
    dragId = l.id;
    e.dataTransfer?.setData("text/plain", l.id);
  });
  r.addEventListener("dragover", (e) => {
    if (dragId && dragId !== l.id) {
      e.preventDefault();
      r.classList.add("dropt");
    }
  });
  r.addEventListener("dragleave", () => r.classList.remove("dropt"));
  r.addEventListener("drop", (e) => {
    e.preventDefault();
    r.classList.remove("dropt");
    const id = dragId;
    dragId = null;
    if (!id || id === l.id) return;
    // dropped on a row: the dragged layer goes just above it in the stack (the list shows the top of the stack first)
    const dragged = layerById(id)!;
    act("update_layer", { layer: dragged.id, changes: { above: l.id } });
  });
  return r;
}

async function addRule(): Promise<void> {
  const v = await modal("Paint by rule", [
    { name: "name", label: "Layer name", value: "Snow" },
    { name: "surface", label: "Surface", type: "select", options: S.schema?.paint.surfaces ?? ["snow"], value: "snow" },
    { name: "above_m", label: "Above (m above sea)", type: "number", value: "800" },
    { name: "slope_max_deg", label: "Slope at most (°, blank = any)", type: "number", value: "" },
  ], "Add");
  if (!v) return;
  const rule: Record<string, number> = {};
  if (v.above_m !== "") rule.above_m = Number(v.above_m);
  if (v.slope_max_deg !== "") rule.slope_max_deg = Number(v.slope_max_deg);
  if (rule.above_m == null && rule.slope_max_deg == null) return toast("give an altitude or a slope", "error");
  const args: ToolArgs["add_layer"] = { type: "paint", name: v.name.trim() || "Rule", props: { surface: v.surface, rule } };
  await act("add_layer", args);
}

async function rename(l: Layer): Promise<void> {
  const v = await modal("Rename layer", [{ name: "name", label: "Name", value: l.name }], "Rename");
  if (v && v.name.trim() && v.name !== l.name) await act("update_layer", { layer: l.id, changes: { name: v.name.trim() } });
}

/** One action on every layer of a group, as one history entry. */
async function groupAct(members: Layer[], changes: Record<string, unknown>, what: string): Promise<void> {
  const ops = members.map((l) => ({ tool: "update_layer", args: { layer: l.id, changes } }));
  if (!ops.length) return;
  try {
    await call("batch", { ops, reason: what });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
  }
}

/** One batch of edits, one history entry. */
async function multiAct(members: Layer[], mk: (l: Layer) => { tool: string; args: Record<string, unknown> }, what: string): Promise<void> {
  const ops = members.map(mk);
  if (!ops.length) return;
  try {
    await call("batch", { ops, reason: what });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
    await refresh();
  }
}

async function scaleGroup(g: string): Promise<void> {
  const v = await modal(`Scale heights of group "${g}"`, [{ name: "factor", label: "factor (2 = twice as tall)", value: "1.5", type: "number" }], "Scale");
  if (!v) return;
  const f = Number(v.factor);
  if (!(f > 0)) return toast("the factor must be a positive number", "error");
  try {
    await call("adjust_heights", { op: "scale", value: f, group: g, reason: `scaled the heights of group ${g} x${f}` });
    await refresh();
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}

function groupHeader(tab: Tab, g: string, members: Layer[]): HTMLElement {
  const open = groupOpen(tab, g);
  const allVisible = members.every((l) => l.visible);
  const allLocked = members.every((l) => l.locked);
  const hdr = h("div", { class: "lgroup", "data-group": g });
  hdr.append(
    h("button", { class: "ib caret", title: open ? "fold the group" : "unfold the group", onclick: () => { setGroupOpen(tab, g, !open); render(); } }, open ? "▾" : "▸"),
    h("span", { class: "lname gname" }, `${g} (${members.length})`),
    h("button", { class: allVisible ? "ib eye" : "ib eye hidden", title: allVisible ? "hide every layer of the group" : "show every layer of the group", onclick: () => void groupAct(members, { visible: !allVisible }, `${allVisible ? "hid" : "showed"} group ${g}`) }, "👁"),
  );
  if (tab === "terrain") hdr.append(h("button", { class: "ib", "data-act": "scale", title: "scale the heights of every layer in this group (one undo step)", onclick: () => void scaleGroup(g) }, "⇕"));
  if (tab === "terrain") hdr.append(h("button", { class: "ib", title: allLocked ? "unlock the group" : "lock the group", onclick: () => void groupAct(members, { locked: !allLocked }, `${allLocked ? "unlocked" : "locked"} group ${g}`) }, allLocked ? "🔒" : "🔓"));
  if (tab === "markup") {
    hdr.append(h("input", { type: "range", class: "opslider", min: "0", max: "1", step: "0.05", value: String(groupOpacity(g)), title: "group opacity (display only, on this screen)", oninput: (e: Event) => { setGroupOpacity(g, Number((e.target as HTMLInputElement).value)); syncMarkup(); } }));
  }
  return hdr;
}

function render(): void {
  const el = root();
  clear(el);
  const p = S.project;
  if (!p) return;
  // selecting something switches to its tab
  const selLayer = layerById(S.selected);
  if (selLayer && tabOf(selLayer) !== S.layerTab && lastSelected !== S.selected) S.layerTab = tabOf(selLayer);
  lastSelected = S.selected;
  const tab = S.layerTab;
  const inTab = (l: Layer) => tabOf(l) === tab;
  const count = (t: Tab) => p.layers.filter((l) => tabOf(l) === t).length;
  el.append(
    h("div", { class: "ptitle ltabs" },
      ...(["terrain", "markup"] as Tab[]).map((t) => h("button", { class: `ltab${t === tab ? " on" : ""}`, "data-tab": t, onclick: () => { S.layerTab = t; render(); } }, `${t === "terrain" ? "Terrain" : "Markup"} (${count(t)})`)),
    ),
  );
  const list = h("div", { class: "llist" });
  const warnBy = new Map<string, number>();
  for (const w of S.warnings) if (w.layer) warnBy.set(w.layer, (warnBy.get(w.layer) ?? 0) + 1);
  const shown = [...p.layers].reverse().filter(inTab);
  const groups = new Map<string, Layer[]>();
  for (const l of shown) if (l.group) groups.set(l.group, [...(groups.get(l.group) ?? []), l]);
  const done = new Set<string>();
  for (const l of shown) {
    if (!l.group) {
      list.append(row(l, warnBy.get(l.name) ?? 0));
      continue;
    }
    if (done.has(l.group)) continue;
    done.add(l.group);
    const members = groups.get(l.group)!;
    list.append(groupHeader(tab, l.group, members));
    if (groupOpen(tab, l.group)) for (const m of members) list.append(row(m, warnBy.get(m.name) ?? 0));
  }
  if (!shown.length) list.append(h("div", { class: "hint" }, tab === "terrain" ? "No terrain layers yet. Draw the island's coastline with the Island tool (I), then add zones (Z)." : "No markup yet. Use the Markup tools in the toolbar to draw notes for the agent, or + Reference to add a picture."));
  el.append(list);
  const sel = selLayer && inTab(selLayer) ? selLayer : undefined;
  if (S.multi.length && !S.multi.includes(S.selected ?? "")) S.multi = [];
  const picked = S.multi.length > 1 ? S.multi.map((id) => layerById(id)).filter((x): x is Layer => !!x) : [];
  if (picked.length > 1) {
    const allVis = picked.every((x) => x.visible);
    const allLock = picked.every((x) => x.locked);
    el.append(
      h("div", { class: "lbtns multibar", "data-k": "multibar" },
        h("b", {}, `${picked.length} layers`),
        h("button", { title: "show or hide all of them (one undo step)", onclick: () => void groupAct(picked, { visible: !allVis }, `${allVis ? "hid" : "showed"} ${picked.length} layers`) }, allVis ? "Hide" : "Show"),
        h("button", { title: "lock or unlock all of them", onclick: () => void groupAct(picked.filter((x) => x.type !== "markup"), { locked: !allLock }, `${allLock ? "unlocked" : "locked"} ${picked.length} layers`) }, allLock ? "Unlock" : "Lock"),
        h("button", { title: "put them all in one group", onclick: async () => { const v = await modal("Group", [{ name: "group", label: "Group name (blank = no group)", value: "" }], "Set"); if (v) await groupAct(picked, { group: v.group.trim() || null }, `grouped ${picked.length} layers`); } }, "Group…"),
        h("button", { title: "copy each of them", onclick: () => void multiAct(picked, (x) => ({ tool: "add_layer", args: { type: x.type, copy_of: x.id } }), `duplicated ${picked.length} layers`) }, "Duplicate"),
        h("button", { class: "danger", title: "delete all of them (one undo step)", onclick: () => void multiAct(picked.filter((x) => x.type !== "island"), (x) => ({ tool: "remove_layer", args: { layer: x.id } }), `deleted ${picked.length} layers`).then(() => { S.multi = []; }) }, "Delete"),
        h("button", { title: "back to one layer", onclick: () => { S.multi = []; changed("selection"); } }, "Clear"),
      ),
    );
  }
  el.append(
    h("div", { class: "lbtns" },
      tab === "terrain" ? h("button", { title: "draw a new zone (Z)", onclick: () => { S.tool = "zone"; changed("tool"); } }, "+ Zone") : null,
      tab === "markup" ? h("button", { id: "addnotes", title: "add another notes layer and select it (the markup tools draw on the selected notes layer)", onclick: () => void addNotesLayer() }, "+ Notes") : null,
      tab === "markup" ? h("button", { id: "addref", title: "add a picture (photo, painting, sketch) to match against the map", onclick: () => pickPictureFile() }, "+ Reference") : null,
      tab === "terrain" ? h("button", { id: "addrule", title: "paint a surface by altitude / slope instead of by hand", onclick: addRule }, "+ Rule") : null,
      tab === "terrain" && !p.layers.some((l) => l.type === "island") ? h("button", { title: "draw the island's coastline (I)", onclick: () => { S.tool = "island"; changed("tool"); } }, "+ Island") : null,
      h("button", { disabled: !sel, onclick: () => sel && act("add_layer", { type: sel.type, copy_of: sel.id }) }, "Duplicate"),
      h("button", { disabled: !sel, onclick: () => move(sel, +1) }, "▲"),
      h("button", { disabled: !sel, onclick: () => move(sel, -1) }, "▼"),
      h("button", { disabled: !sel, title: "put the layer in a group (folders you can fold away)", onclick: () => sel && void setGroup(sel) }, "Group…"),
      tab === "markup" ? h("button", { title: "hide the finished items of every markup layer", onclick: () => void groupAct(p.layers.filter((l) => l.type === "markup"), { hide_done: !p.layers.filter((l) => l.type === "markup").every((l) => l.hide_done) }, "toggled hide-done on all markup") }, "Hide done") : null,
      h("button", { class: "danger", disabled: !sel, onclick: () => sel && act("remove_layer", { layer: sel.id }) }, "Delete"),
    ),
    h("div", { class: "hint" }, "Top of the list = top of the stack. Drag rows to reorder. Double-click a name to rename. Ctrl-click picks several layers, Shift-click a range."),
  );
}

let lastSelected: string | null = null;

async function setGroup(l: Layer): Promise<void> {
  const v = await modal("Group", [{ name: "group", label: "Group name (blank = no group)", value: l.group ?? "" }], "Set");
  if (v) await act("update_layer", { layer: l.id, changes: { group: v.group.trim() || null } });
}

async function move(l: Layer | undefined, dir: number): Promise<void> {
  if (!l) return;
  const layers = S.project!.layers;
  const i = layers.findIndex((x) => x.id === l.id);
  const j = i + dir;
  if (j < 0 || j >= layers.length) return;
  await act("update_layer", { layer: l.id, changes: { to_index: j } });
}

export function initLayers(): void {
  onChange((what) => {
    if (what.has("project") || what.has("selection") || what.has("warnings") || what.has("geometry")) render();
  });
}


/** A new, empty notes layer; new strokes go on it from now on. */
export async function addNotesLayer(): Promise<void> {
  const names = new Set((S.project?.layers ?? []).map((l) => l.name));
  let n = 2, name = "Notes";
  while (names.has(name)) name = `Notes ${n++}`;
  try {
    const r = await call<{ layer_id: string }>("add_layer", { type: "markup", name, props: { purpose: "notes", colour: S.markupColour }, reason: "added a notes layer" });
    S.selected = r.layer_id; // the markup tools draw on the selected notes layer
    S.multi = [];
    changed("project", "selection");
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error");
  }
}
