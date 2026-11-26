/** The Land layer's properties panel (v7 E1/E7): procedural ground over the whole map or a polygon, and what the map edge does. */
import { act, commonSection, numField, row, section, selField } from "./props";
import type { Layer } from "./types";

export function landPanel(l: Layer): HTMLElement {
  const upd = (changes: Record<string, unknown>) => act("update_layer", { layer: l.id, changes });
  const num = (key: string, label: string, hint: string, o: { min?: number; max?: number; step?: number } = {}) =>
    row(label, numField(`land.${key}`, l[key] as number, (v) => v !== null && upd({ [key]: v }), o), hint);
  const whole = ((l.shape as { points?: unknown[] } | undefined)?.points?.length ?? 0) < 3;
  const div = document.createElement("div");
  div.append(
    commonSection(l, "Land layer", upd),
    section("Ground",
      row("area", document.createTextNode(whole ? "the whole map (draw a polygon with the vertex tool to limit it)" : "the polygon") as unknown as HTMLElement),
      row("noise", selField("land.noise", String(l.noise), [["fbm", "fbm (rolling)"], ["ridged", "ridged (crests)"], ["billowy", "billowy (humps)"], ["cellular", "cellular (bumps)"], ["warped", "warped (twisting)"]], (v) => upd({ noise: v })), "the character of the fill"),
      row("mode", selField("land.mode", String(l.mode), [["set", "set (replace the ground)"], ["add", "add (to the ground)"]], (v) => upd({ mode: v }))),
      num("base_m", "base height (m)", "mean height above sea level (set)", { step: 10 }),
      num("amplitude_m", "amplitude (m)", "noise of +-1 is this many metres", { min: 0, step: 5 }),
      num("wavelength_m", "largest feature (m)", "", { min: 20, step: 100 }),
      num("octaves", "octaves", "layers of detail", { min: 1, max: 10, step: 1 }),
      num("warp_m", "warp (m)", "warped: how far coordinates are pushed", { min: 0, step: 50 }),
      num("seed_offset", "seed offset", "another arrangement of the same settings", { min: 0, step: 1 }),
      num("feather_m", "polygon feather (m)", "the polygon's edge fades over this", { min: 0 }),
    ),
    section("Map edge",
      row("edge", selField("land.edge", String(l.edge), [["open", "open (runs off the map)"], ["fade", "fade (to a low height)"], ["sea", "sea (falls into water)"]], (v) => upd({ edge: v })), "what the edge of the map does"),
      num("edge_m", "edge width (m)", "", { min: 1, step: 100 }),
      num("edge_height_m", "fade height (m)", "fade: height above sea level at the edge", { step: 5 }),
      num("edge_depth_m", "sea depth (m)", "sea: depth below sea level at the edge", { min: 0, step: 5 }),
    ),
  );
  return div;
}
