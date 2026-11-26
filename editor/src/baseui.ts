/** The Base layer's properties panel (phase C): the coarse grid and the list of mask operations (raise / lower / smooth / flatten over a polygon with a feather). */
import { h } from "./dom";
import { act, checkField, commonSection, numField, section, selField } from "./props";
import { S } from "./store";
import type { Layer } from "./types";

type Op = { id: string; op: string; value_m?: number; height_m?: number | null; radius_m?: number; feather_m?: number; strength?: number; enabled?: boolean; shape?: { points?: unknown[] }; field?: unknown; note?: string };

export function basePanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const ops = (l.ops ?? []) as Op[];
  const kids: (Node | null)[] = [
    h("div", { class: "hint" }, "The Base layer reshapes the ground in coarse masks, without painting by hand: raise, lower, smooth or flatten inside a polygon, with a soft edge. Operations can be switched off at any time. Layers above it (dunes, rivers) sit on top of the result."),
    h("div", { class: "row" }, h("label", {}, "Grid cell (m)"), numField("base.cell", l.cell_m as number, (v) => v !== null && void upd({ cell_m: v }), { min: 1, step: 1 })),
    h("div", { class: "row" }, h("label", {}, "Clip to island"), checkField("base.clip", !!l.clip_to_island, (v) => void upd({ clip_to_island: v }))),
  ];
  for (const o of ops) {
    const set = (value: Record<string, unknown>) => act("update_item", { layer: l.id, path: `ops[${o.id}]`, value });
    const isField = o.op === "field";
    const line: (Node | null)[] = [h("b", {}, `${o.id} ${o.op}`), checkField(`base.${o.id}.en`, o.enabled !== false, (v) => void set({ enabled: v }))];
    if (!isField) {
      if (o.op === "raise" || o.op === "lower") line.push(numField(`base.${o.id}.v`, o.value_m, (v) => v !== null && void set({ value_m: v }), { min: 0, step: 1 }));
      if (o.op === "flatten") line.push(numField(`base.${o.id}.h`, o.height_m ?? null, (v) => void set({ height_m: v }), { nullable: true, placeholder: "mean" }));
      if (o.op === "smooth") line.push(numField(`base.${o.id}.r`, o.radius_m, (v) => v !== null && void set({ radius_m: v }), { min: 1 }));
      line.push(numField(`base.${o.id}.f`, o.feather_m, (v) => v !== null && void set({ feather_m: v }), { min: 0 }));
      line.push(numField(`base.${o.id}.s`, o.strength, (v) => v !== null && void set({ strength: v }), { min: 0, max: 1, step: 0.1 }));
    } else {
      line.push(h("span", { class: "hint" }, "written by Compensate (read-only)"));
    }
    line.push(h("button", { class: "danger", onclick: () => void act("remove_item", { layer: l.id, path: `ops[${o.id}]` }) }, "×"));
    kids.push(h("div", { class: "btnrow" }, ...line));
  }
  if (!ops.length) kids.push(h("div", { class: "hint" }, "No operations yet."));
  kids.push(h("div", { class: "hint" }, "Fields per row: on/off, amount (m, or the blur radius for smooth), feather (m), strength 0-1."));
  // add an operation using the outline of another layer
  let kind = "raise", from = "";
  const srcs = (S.project?.layers ?? []).filter((x) => ["zone", "paint", "dunes"].includes(x.type) && x.id !== l.id).map((x): [string, string] => [x.id, x.name]);
  const srcSel = selField("base.new.from", "", [["", "(outline of layer…)"], ...srcs], (v) => { from = v; });
  kids.push(
    h("div", { class: "btnrow" },
      selField("base.new.op", kind, ["raise", "lower", "flatten", "smooth"], (v) => { kind = v; }),
      srcSel,
      h("button", { onclick: () => from && void act("add_item", { layer: l.id, list_name: "ops", item: { op: kind, from_layer: from, value_m: 1, radius_m: 60 } }) }, "Add"),
    ),
  );
  return h("div", {}, commonSection(l, "Base layer", upd), section(`Operations (${ops.length})`, ...kids));
}
