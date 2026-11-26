/** v6 X4: the Line layer's properties panel (valley / cliff,) and the "accept this proposal as…" buttons for traced edges. */
import { call } from "./api";
import { h, toast } from "./dom";
import { act, checkField, commonSection, numField, row, section, selField } from "./props";
import { S, changed } from "./store";
import type { Layer } from "./types";

const PROFILES = ["v", "u", "box"];

export function linePanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const cliff = l.kind === "cliff";
  const nodes = (l.nodes ?? []) as { id: string; x: number; y: number; height_m?: number; width_m?: number }[];
  const df = (l.defaults ?? {}) as { height_m: number; width_m: number; profile: string };
  const rivers = (S.project?.layers ?? []).filter((x) => x.type === "network" && x.kind === "river");
  const info = h("div", { class: "evalinfo hint", "data-line": l.id }, "");
  call<any>("get_layer", { layer: l.id, detail: "stats" })
    .then((r) => {
      const t = document.querySelector(`[data-line="${l.id}"]`) as HTMLElement | null;
      if (!t) return;
      t.textContent = r.problem ? `Problem: ${r.problem}` : `Built: ${r.chains ?? 0} line(s), deepest cut ${r.max_cut_m ?? 0} m${r.note ? `. ${r.note}` : ""}`;
    })
    .catch(() => undefined);
  const wrap = h("div", {});
  wrap.append(commonSection(l, cliff ? "Cliff" : "Valley", upd));
  const shape: (Node | null)[] = [
    h("div", { class: "hint" }, cliff
      ? "The line is the cliff TOP. The ground drops on the face side, at the face angle, into a scree apron, and the lowered ground merges back over the reach. Nothing changes on the other side. Draw with the Cliff tool (Shift+C); Alt-click a node deletes it."
      : "The ground is lowered along the line to the floor and rises back to the surroundings either side. Draw with the Valley tool (Shift+G); Alt-click a node deletes it."),
    row(cliff ? "height (m)" : "depth (m)", numField("df.h", df.height_m, (v) => v !== null && upd({ defaults: { height_m: v } }), { min: 0 }), cliff ? "how far below the top the foot lies, at most" : "how far below the surrounding ground the floor lies"),
    row(cliff ? "reach (m) / width" : "width (m)", numField("df.w", df.width_m, (v) => v !== null && upd({ defaults: { width_m: v } }), { min: 1 }), cliff ? "the default per-node width: the distance over which the lowered ground merges back" : "distance from the line to where the sides meet the ground"),
  ];
  if (cliff) {
    shape.push(
      row("face side", selField("face", String(l.face), ["left", "right"], (v) => upd({ face: v })), "left or right of the line, looking from the first point to the last"),
      row("face angle (°)", numField("face_deg", l.face_deg, (v) => v !== null && upd({ face_deg: v }), { min: 20, max: 89, step: 1 })),
      row("scree (m)", numField("scree_m", l.scree_m, (v) => v !== null && upd({ scree_m: v }), { min: 0 }), "the apron at the foot where the face eases out"),
      row("reach (m)", numField("reach_m", l.reach_m, (v) => v !== null && upd({ reach_m: v }), { min: 0 }), "how far past the foot the lowered ground takes to merge back"),
    );
  } else {
    shape.push(
      row("section", selField("profile", df.profile, PROFILES, (v) => upd({ defaults: { profile: v } })), "v: straight sides; u: rounded floor; box: flat floor, steep sides"),
      row("follow river", selField("follow", l.follow ?? "", [["", "none: depth below the ground"], ...rivers.map((r) => [r.name, r.name] as [string, string])], (v) => upd({ follow: v || null })), "the floor tracks that river's bed instead (the river must lie below this layer)"),
    );
  }
  shape.push(
    row("junction blend (m)", numField("junction_blend_m", l.junction_blend_m, (v) => v !== null && upd({ junction_blend_m: v }), { min: 0 }), "how softly branches meet"),
    row("clip to island", checkField("clip_to_island", !!l.clip_to_island, (v) => upd({ clip_to_island: v }))),
    row("crisp", checkField("crisp", !!l.crisp, (v) => upd({ crisp: v })), "protect the shape from later noise and erosion"),
    info,
  );
  wrap.append(section("Shape", ...shape));
  const selId = S.selectedNode;
  const sel = nodes.find((n) => n.id === selId);
  const kids: (Node | null)[] = [h("div", { class: "btnrow" }, ...nodes.map((n) => h("button", { class: n.id === selId ? "primary" : "", onclick: () => { S.selectedNode = n.id; changed("selection"); } }, n.id)))];
  if (sel) {
    const set = (props: Record<string, unknown>) => act("update_item", { layer: l.id, path: `nodes[${sel.id}]`, value: props });
    kids.push(
      row(cliff ? "height (m)" : "depth (m)", numField("ln.h", sel.height_m ?? df.height_m, (v) => v !== null && set({ height_m: v }), { min: 0 })),
      row(cliff ? "reach (m)" : "width (m)", numField("ln.w", sel.width_m ?? df.width_m, (v) => v !== null && set({ width_m: v }), { min: 1 })),
      h("button", { class: "danger", onclick: () => { S.selectedNode = null; void act("remove_item", { layer: l.id, path: `nodes[${sel.id}]`, bridge: true }); } }, "Remove node"),
    );
  } else kids.push(h("div", { class: "hint" }, "Click a node on the map (or above) to give it its own depth and width."));
  wrap.append(section("Nodes", ...kids));
  return wrap;
}

/** Buttons for one proposed line (a trace_edges result, or a line the agent or person drew in a Proposals layer). */
export function acceptLineButtons(itemId: string, after: () => void): HTMLElement {
  const go = async (kind: string) => {
    try {
      const r = await call<{ layer_id?: string }>("markup", { action: "build", item: itemId, args: { kind }, reason: `accepted a traced line as a ${kind}` });
      toast(`made a ${kind} layer from the proposal`, "info", 3500);
      after();
      if (r.layer_id) { S.selected = r.layer_id; S.selectedNode = null; changed("selection"); }
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e), "error", 8000);
    }
  };
  return h("span", { class: "btnrow" }, ...["cliff", "valley", "ridge"].map((k) => h("button", { title: `make this line a ${k}`, onclick: () => void go(k) }, `as ${k}`)));
}
