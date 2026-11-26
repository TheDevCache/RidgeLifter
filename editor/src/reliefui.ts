/** v6 X3: the Relief layer's properties panel and the mesh panel's edge tracing. */
import { call } from "./api";
import { h } from "./dom";
import { act, checkField, commonSection, numField, row, section, selField } from "./props";
import { S } from "./store";
import { toast } from "./dom";
import type { Layer } from "./types";

export function reliefPanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>, reason?: string) => act("update_layer", { layer: l.id, changes, ...(reason ? { reason } : {}) });
  const layers = S.project?.layers ?? [];
  const meshes = layers.filter((x) => x.type === "mesh");
  const paints = layers.filter((x) => x.type === "paint");
  const nPts = l.shape?.points?.length ?? 0;
  const info = h("div", { class: "evalinfo hint", "data-relief": l.id }, "");
  call<any>("get_layer", { layer: l.id, detail: "stats" })
    .then((r) => {
      const t = document.querySelector(`[data-relief="${l.id}"]`) as HTMLElement | null;
      if (!t) return;
      if (r.problem) { t.textContent = `Problem: ${r.problem}`; return; }
      t.textContent = `Built: covers ${r.covered_km2} km², changes the ground by up to ${r.max_change_m} m${r.mesh_nodata_fraction ? `, ${(r.mesh_nodata_fraction * 100).toFixed(0)}% of the mask has no mesh data` : ""}`;
    })
    .catch(() => undefined);
  const meshOpts: [string, string][] = [["", meshes.length ? "choose a mesh…" : "no mesh layer yet (add_mesh)"], ...meshes.map((m) => [m.name, m.name] as [string, string])];
  const maskOpts: [string, string][] = [["", "the polygon"], ...paints.map((m) => [m.name, `paint: ${m.name}`] as [string, string])];
  const curMesh = layers.find((x) => x.type === "mesh" && (x.id === l.mesh || x.name === l.mesh));
  return h("div", {},
    commonSection(l, "Relief", upd),
    section("Source",
      h("div", { class: "hint" }, "Takes heights from a guide mesh or heightmap, only inside the mask, and nothing outside it. The mesh itself stays a guide: this layer is the one place its heights reach the ground."),
      row("mesh", selField("relief.mesh", curMesh?.name ?? "", meshOpts, (v) => upd({ mesh: v || null }))),
      info,
    ),
    section("Mask",
      h("div", { class: "hint" }, nPts >= 3 ? `polygon of ${nPts} points` : "no polygon yet: draw one with the Relief tool (Shift+R), or pick a paint layer below it as the mask"),
      row("mask from", selField("relief.mask", l.mask_layer ?? "", maskOpts, (v) => upd({ mask_layer: v || null })), "a painted 0..1 layer (it must lie below this layer in the list)"),
      row("feather (m)", numField("feather_m", l.feather_m, (v) => v !== null && upd({ feather_m: v }), { min: 0 }), "the polygon's edge fades over this"),
      row("coast fade (m)", numField("coast_fade_m", l.coast_fade_m, (v) => v !== null && upd({ coast_fade_m: v }), { min: 0 }), "0 off; otherwise the effect ramps from nothing at the coast to full this far inland, so the mesh's coast errors do not leak in"),
      row("clip to island", checkField("clip_to_island", !!l.clip_to_island, (v) => upd({ clip_to_island: v }))),
    ),
    section(`Placements (${((l.placements as any[]) ?? []).length})`,
      h("div", { class: "hint" }, "Without placements the source stays where its mesh layer put it. Each placement puts it at a spot, turned and enlarged: a stamp used more than once."),
      ...((l.placements as any[]) ?? []).map((p) => {
        const set = (value: Record<string, unknown>) => act("update_item", { layer: l.id, path: `placements[${p.id}]`, value });
        return h("div", { class: "btnrow" }, h("b", {}, p.id),
          numField(`pl.${p.id}.x`, p.x, (v) => v !== null && set({ x: v, y: p.y, space: "m" }), { step: 50 }),
          numField(`pl.${p.id}.y`, p.y, (v) => v !== null && set({ x: p.x, y: v, space: "m" }), { step: 50 }),
          numField(`pl.${p.id}.r`, p.rotation_deg, (v) => v !== null && set({ rotation_deg: v }), { min: -360, max: 360, step: 5 }),
          numField(`pl.${p.id}.s`, p.scale, (v) => v !== null && set({ scale: v }), { min: 0.05, max: 20, step: 0.1 }),
          h("button", { class: "danger", onclick: () => void act("remove_item", { layer: l.id, path: `placements[${p.id}]` }) }, "×"));
      }),
      h("div", { class: "hint" }, "Fields: x, y (world m), turn (°), size (×)."),
      h("button", { onclick: () => { void act("add_item", { layer: l.id, list_name: "placements", item: { x: 0.5, y: 0.5, space: "norm" } }); } }, "Add placement"),
    ),
    section("Band",
      row("band", selField("relief.band", String(l.band), [["detail", "detail (finer than band size)"], ["broad", "broad (the low-pass)"], ["bandpass", "bandpass (between two sizes)"], ["full", "full"]], (v) => upd({ band: v })), "detail: only the relief finer than the band size; broad: the mesh's large shape; full: everything"),
      row("band size (m)", numField("band_m", l.band_m, (v) => v !== null && upd({ band_m: v }), { min: 5 }), "the low-pass radius that splits broad from detail"),
      String(l.band) === "bandpass" ? row("bandpass sizes (m)", h("span", {}, numField("bp.lo", (l.bandpass_m as number[])?.[0], (v) => v !== null && upd({ bandpass_m: [v, (l.bandpass_m as number[])?.[1] ?? 600] }), { min: 5 }), numField("bp.hi", (l.bandpass_m as number[])?.[1], (v) => v !== null && upd({ bandpass_m: [(l.bandpass_m as number[])?.[0] ?? 60, v] }), { min: 6 })), "features smaller than the first size are left out (a low-poly mesh's facets) and so are those larger than the second (the mesh's overall slope)") : null,
      row("mode", selField("relief.mode", String(l.mode), [["add", "add (to the ground)"], ["set", "set (replace the ground's band)"]], (v) => upd({ mode: v })), "add lays the band on the ground; set swaps the ground's own band for the mesh's (full: the ground is replaced)"),
      row("scale", numField("scale", l.scale, (v) => v !== null && upd({ scale: v }), { step: 0.1 }), "multiplies the sampled band"),
      row("offset (m)", numField("offset_m", l.offset_m, (v) => v !== null && upd({ offset_m: v })), "added to it"),
    ),
    section("Finishing",
      row("crisp", checkField("crisp", !!l.crisp, (v) => upd({ crisp: v })), "no detail noise or erosion on the result"),
      row("noise scale", numField("noise_scale", l.noise_scale, (v) => v !== null && upd({ noise_scale: v }), { min: 0, step: 0.1 })),
      row("erosion scale", numField("erosion_scale", l.erosion_scale, (v) => v !== null && upd({ erosion_scale: v }), { min: 0, step: 0.1 })),
    ),
  );
}

/** The mesh panel's edge tracing: proposes lines, changes nothing. */
export function traceSection(l: Layer): HTMLElement {
  let brk = 25, len = 150;
  const out = h("div", { class: "hint", "data-k": "trace-report" }, "");
  return section("Trace edges",
    h("div", { class: "hint" }, "Finds where the mesh's slope changes sharply (cliff tops, rims, knife crests) and proposes each as a line in the Proposals layer. Nothing in the terrain changes; accept, edit or reject each line."),
    row("least break (°)", numField("trace.brk", brk, (v) => v !== null && (brk = v), { min: 1, max: 89 }), "the least change of slope angle across a line"),
    row("least length (m)", numField("trace.len", len, (v) => v !== null && (len = v), { min: 1 })),
    h("button", { id: "tracebtn", onclick: async (e: Event) => {
      const b = e.target as HTMLButtonElement;
      b.disabled = true;
      out.textContent = "tracing…";
      try {
        const r = await call<any>("generate", { kind: "traced_edges", layer: l.id, args: { min_break_deg: brk, min_length_m: len } });
        out.textContent = r.written ? `${r.written} lines proposed${r.found > r.written ? ` (the longest of ${r.found})` : ""}: see ${r.markup_layer}` : String(r.note ?? "nothing found");
        toast(out.textContent, "info", 5000);
      } catch (err) {
        out.textContent = String((err as any)?.message ?? err);
      }
      b.disabled = false;
    } }, "Trace edges"),
    out,
  );
}
