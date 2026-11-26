import { call, ApiError } from "./api";
import type { ToolArgs, ToolName } from "./api_tools";
import { acceptLineButtons } from "./lineui";
import type { MarkupItem, VariantSet, XY } from "./types";
import { clear, h, modal, timeText, toast } from "./dom";
import { focusOn, flashLayer } from "./map";
import { refresh } from "./refresh";
import { flyingCount, flyingLeft, flyingPanel } from "./flying";
import { S, changed, layerByName, onChange } from "./store";

type Tab = "activity" | "history" | "warnings" | "markup" | "variants" | "flying";
let mkFilter = "all";
let tab: Tab = "activity";

const body = () => document.getElementById("tabbody")!;
const tabs = () => document.getElementById("tabs")!;

function selectByName(names: string[] | undefined): void {
  const l = names && names.length ? layerByName(names[0]) : undefined;
  if (l) {
    S.selected = l.id;
    S.selectedEdges = [];
    changed("selection");
    flashLayer(l.id);
  }
}

function renderTabs(): void {
  const el = tabs();
  clear(el);
  const openMk = markupItems().filter((x) => x.it.status === "open").length;
  const counts: Record<Tab, string> = { activity: String(S.activity.length), history: String(S.history.length), warnings: String(S.warnings.length), markup: `${openMk} open`, variants: String(S.variants.length), flying: flyingCount() };
  (["activity", "history", "warnings", "markup", "variants", "flying"] as Tab[]).forEach((t) => {
    el.append(
      h("button", { id: `tab-${t}`, class: `tab${t === tab ? " on" : ""}${t === "warnings" && S.warnings.length ? " warn" : ""}${t === "markup" && openMk ? " warn" : ""}`, onclick: () => { tab = t; if (t !== "flying") flyingLeft(); if (t === "variants") void loadVariants(); renderAll(); } }, `${t[0].toUpperCase()}${t.slice(1)} (${counts[t]})`),
    );
  });
}

function activity(): HTMLElement {
  const box = h("div", { class: "feed" });
  if (!S.activity.length) box.append(h("div", { class: "hint" }, "Edits from you and from the agent appear here the moment they happen."));
  for (const a of [...S.activity].reverse()) {
    box.append(
      h("div", { class: `fline ${a.kind} who-${a.who}`, onclick: () => selectByName(a.layers) },
        h("span", { class: "time" }, timeText(a.time)),
        h("span", { class: "who" }, a.who),
        h("span", { class: "txt" }, a.kind === "status" ? `working on: ${a.text}` : a.text),
        a.reason ? h("span", { class: "why" }, a.reason) : null,
      ),
    );
  }
  return box;
}

async function undo(id: string, force = false): Promise<void> {
  try {
    await call("history", { action: "undo", id, force });
  } catch (e) {
    const msg = e instanceof ApiError ? e.message : String(e);
    toast(msg, "error", 9000);
  }
}

function historyPanel(): HTMLElement {
  const box = h("div", { class: "feed" });
  if (!S.history.length) box.append(h("div", { class: "hint" }, "No edits in this session yet."));
  for (const e of S.history) {
    box.append(
      h("div", { class: `fline who-${e.who}${e.undone ? " undone" : ""}` },
        h("span", { class: "time" }, timeText(e.time)),
        h("span", { class: "who" }, e.who),
        h("span", { class: "txt", onclick: () => selectByName(e.layers) }, e.undoes ? `↶ ${e.summary}` : e.summary),
        e.reason ? h("span", { class: "why" }, e.reason) : null,
        h("button", { class: "mini", title: "undo this one edit (it says which later edits conflict)", onclick: () => undo(e.id) }, "undo"),
      ),
    );
  }
  return box;
}

function warningsPanel(): HTMLElement {
  const box = h("div", { class: "feed" });
  if (!S.warnings.length) box.append(h("div", { class: "hint" }, "No warnings."));
  for (const w of S.warnings) {
    box.append(
      h("div", { class: `fline wr ${w.severity}`, onclick: () => { focusOn(w.x_m, w.y_m); const l = w.layer ? layerByName(w.layer) : undefined; if (l) { S.selected = l.id; changed("selection"); } } },
        h("span", { class: "code" }, w.code.replace("W_", "")),
        h("span", { class: "txt" }, w.message),
      ),
    );
  }
  return box;
}

// ----------------------------------------------------------------------------- markup and pins

interface MkEntry { layer: string; purpose: string; it: MarkupItem; n: number }

function markupItems(): MkEntry[] {
  const out: MkEntry[] = [];
  for (const l of S.project?.layers ?? []) {
    if (l.type !== "markup") continue;
    (l.items as MarkupItem[]).forEach((it, i) => out.push({ layer: l.name, purpose: l.purpose as string, it, n: i + 1 }));
  }
  return out;
}

async function mk<K extends ToolName>(tool: K, args: ToolArgs[K]): Promise<void> {
  try {
    await call(tool, args);
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 8000);
  }
}

async function buildFrom(e: MkEntry): Promise<void> {
  const kinds = e.it.kind === "polygon" || e.it.kind === "pen" ? ["zone", "paint", "hill"] : e.it.kind === "pin" || e.it.kind === "text" ? ["hill"] : ["network", "paint"];
  const v = await modal("Build this as a layer", [
    { name: "type", label: "Layer type", type: "select", options: kinds, value: kinds[0] },
    { name: "name", label: "Name", value: e.it.text.slice(0, 30) || "" },
    { name: "height", label: "Height m (zone / hill, 0 = default)", type: "number", value: String(e.it.props.height_m ?? "") },
    { name: "surface", label: "Surface (paint)", type: "select", options: S.schema?.paint.surfaces ?? ["rock"], value: String(e.it.props.surface ?? "rock") },
    { name: "netkind", label: "Network kind", type: "select", options: ["river", "canyon", "path"], value: String(e.it.props.kind ?? "river") },
  ], "Build");
  if (!v) return;
  const props: Record<string, unknown> = {};
  if (v.type === "zone") Object.assign(props, { op: "extrude", height_mode: "relative", ...(Number(v.height) ? { height_m: Number(v.height) } : {}) });
  if (v.type === "hill" && Number(v.height)) props.height_m = Number(v.height);
  if (v.type === "paint") props.surface = v.surface;
  if (v.type === "network") props.kind = v.netkind;
  await mk("markup", { action: "build", item: e.it.id, args: { type: v.type, name: v.name.trim() || undefined, props }, reason: "built from markup" });
}

function mkRow(e: MkEntry): HTMLElement[] {
  const it = e.it;
  const reply = h("input", { type: "text", placeholder: "reply…", "data-k": `reply-${it.id}`, onkeydown: (ev: KeyboardEvent) => { if (ev.key === "Enter") void send(); } });
  const send = async () => {
    const t = (reply as HTMLInputElement).value.trim();
    if (!t) return;
    await mk("markup", { action: "status", item: it.id, args: { status: it.status, reply: t } });
  };
  const rows: HTMLElement[] = [
    h("div", { class: `mkrow who-${it.author === "user" ? "user" : "agent"} ${it.status}`, "data-item": it.id, "data-status": it.status },
      h("span", { class: "n", title: e.layer }, it.kind === "pin" ? `#${e.n}` : ({ pen: "✎", line: "╱", arrow: "➚", polygon: "▱", text: "T", pin: "" } as Record<string, string>)[it.kind]),
      h("span", { class: `stat ${it.status}` }, it.status),
      h("span", { class: "dim", title: `${e.layer} (${e.purpose})` }, it.author),
      h("input", { type: "text", value: it.text, placeholder: "(no text)", "data-k": `mktext-${it.id}`, onchange: (ev: Event) => void mk("markup", { action: "update", item: it.id, args: { changes: { text: (ev.target as HTMLInputElement).value } } }) }),
      h("div", { class: "acts" },
        h("button", { title: "show it on the map", onclick: () => { S.markupFocus = it.id; changed("markupfocus"); const c = it.kind === "polygon" ? centroid(it.points) : it.points[0]; focusOn(c[0], c[1]); } }, "locate"),
        it.status !== "acknowledged" && it.status !== "done" ? h("button", { onclick: () => void mk("markup", { action: "status", item: it.id, args: { status: "acknowledged" } }) }, "ack") : null,
        it.status !== "done" ? h("button", { "data-act": "done", onclick: () => void mk("markup", { action: "status", item: it.id, args: { status: "done" } }) }, "done") : h("button", { onclick: () => void mk("markup", { action: "status", item: it.id, args: { status: "open" } }) }, "reopen"),
        it.kind !== "pin" && it.kind !== "text" ? h("button", { "data-act": "build", title: "turn this into a real layer (zone, paint, river, hill…)", onclick: () => void buildFrom(e) }, "build…") : null,
        (it.kind === "line" || it.kind === "pen" || it.kind === "arrow") && e.purpose === "proposal" && it.status !== "done" ? acceptLineButtons(it.id, () => undefined) : null,
        h("button", { class: "danger", onclick: () => void mk("markup", { action: "remove", item: it.id }) }, "✕"),
      ),
    ),
  ];
  if (it.thread.length) rows.push(h("div", { class: "mkthread" }, ...it.thread.map((m) => h("div", {}, h("b", { class: m.who === "user" ? "user" : "agent" }, m.who), ` ${m.text}`))));
  rows.push(h("div", { class: "mkreply" }, reply, h("button", { onclick: send }, "reply")));
  return rows;
}

function centroid(pts: XY[]): XY {
  return [pts.reduce((a, p) => a + p[0], 0) / pts.length, pts.reduce((a, p) => a + p[1], 0) / pts.length];
}

function markupPanel(): HTMLElement {
  const box = h("div", { class: "feed" });
  const all = markupItems();
  const filt = (x: MkEntry) => (mkFilter === "all" ? true : mkFilter === "open" ? x.it.status === "open" : mkFilter === "pins" ? x.purpose === "pins" : mkFilter === "proposals" ? x.purpose === "proposal" : x.purpose === "notes");
  box.append(
    h("div", { class: "mkfilter" }, "Show",
      h("select", { id: "mkfilter", onchange: (e: Event) => { mkFilter = (e.target as HTMLSelectElement).value; renderAll(); } },
        ...["all", "open", "pins", "notes", "proposals"].map((o) => h("option", { value: o, selected: o === mkFilter }, o))),
      h("span", {}, `${all.length} item(s). Draw with the Markup tools in the toolbar; the agent reads these and answers here. Proposals are the agent's suggestions: build or dismiss them.`),
      h("button", { class: "mini", title: "delete every finished item", onclick: () => void Promise.all((S.project?.layers ?? []).filter((l) => l.type === "markup").map((l) => mk("markup", { action: "remove", args: { layer: l.id, status: "done" } }))) }, "clear done"),
    ),
  );
  const shown = all.filter(filt).sort((a, b) => (a.it.status === "done" ? 1 : 0) - (b.it.status === "done" ? 1 : 0));
  if (!shown.length) box.append(h("div", { class: "hint" }, "Nothing here yet. Pick Pen, Arrow, Area or Pin in the toolbar and mark something on the map."));
  for (const e of shown) box.append(...mkRow(e));
  return box;
}

// ----------------------------------------------------------------------------- variants

export async function loadVariants(): Promise<void> {
  try {
    S.variants = (await call<{ variants: VariantSet[] }>("variants", { action: "list" })).variants;
    changed("variants");
  } catch {
    /* engine away */
  }
}

function showBig(src: string): void {
  const box = document.getElementById("modal")!;
  clear(box);
  box.append(h("img", { class: "bigimg", src, onclick: () => { box.hidden = true; clear(box); } }));
  box.hidden = false;
}

function variantsPanel(): HTMLElement {
  const box = h("div", { class: "feed" });
  if (!S.variants.length) box.append(h("div", { class: "hint" }, "No variants yet. The agent can try several alternatives side by side (the variants tool) without touching your document; they appear here, with an Apply button for each."));
  for (const set of [...S.variants].reverse()) {
    const url = `/api/variants/${set.id}.png`;
    box.append(
      h("div", { class: "vset", "data-set": set.id },
        h("img", { src: url, alt: `variants ${set.id}`, onclick: () => showBig(url) }),
        h("div", { class: "vlist" },
          h("div", { class: "dim" }, `set ${set.id} · ${timeText(set.created)}`, set.stale ? h("span", { class: "stale" }, " · the document has changed since") : null),
          ...set.variants.map((v, i) =>
            h("div", { class: "vrow" },
              h("span", { class: "vname" }, `${i + 1}. ${v.name}`),
              v.error ? h("span", { class: "verr", title: v.error }, "failed") : h("span", { class: "dim" }, `peak ${v.peak_m} m · land ${v.land_percent}%${v.warnings?.length ? " · " + v.warnings.join(", ") : ""}`),
              v.error ? null : h("button", { "data-variant": v.id, class: "primary", onclick: () => void mk("variants", { action: "apply", id: v.id }) }, "Apply"),
            )),
        ),
      ),
    );
  }
  return box;
}

function renderAll(): void {
  renderTabs();
  const el = body();
  clear(el);
  el.append(tab === "activity" ? activity() : tab === "history" ? historyPanel() : tab === "warnings" ? warningsPanel() : tab === "markup" ? markupPanel() : tab === "flying" ? flyingPanel() : variantsPanel());
}

export function initBottom(): void {
  onChange((what) => {
    if (what.has("activity") || what.has("history") || what.has("warnings") || what.has("variants") || what.has("flying") || (what.has("project") && tab === "markup")) {
      // typing into a markup field must survive a refresh: re-render only when no field of this panel is focused
      const a = document.activeElement as HTMLElement | null;
      if (a && body().contains(a) && a.tagName === "INPUT" && !what.has("variants") && !what.has("activity")) return renderTabs();
      renderAll();
    } else if (what.has("project")) renderTabs();
  });
  void loadVariants();
  renderAll();
}

export { refresh };
