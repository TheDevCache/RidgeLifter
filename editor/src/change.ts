import { showChangeOutline } from "./map";
import { setStatusExtra } from "./map_status";
import { S } from "./store";

/** After an edit, ask the engine which area changed by more than 1 m in the composition and outline it on the map.
 *  Anything changing far from where the person edited is then visible at once. */
let seq = 0;
let clearTimer = 0;

export async function showChange(): Promise<void> {
  const my = ++seq;
  try {
    const r = await fetch("/api/change.png", { cache: "no-store" });
    if (my !== seq) return;
    const info = JSON.parse(r.headers.get("X-Change") || "{}") as { area_km2?: number; extent_m?: number };
    if (!info.area_km2) return; // nothing changed (a markup edit, a rename): say nothing
    const note = `changed: ${(info.area_km2 ?? 0).toFixed(info.area_km2 && info.area_km2 < 1 ? 2 : 1)} km²`;
    setStatusExtra(note);
    window.clearTimeout(clearTimer);
    clearTimer = window.setTimeout(() => setStatusExtra(""), 6000);
    if (r.status !== 200 || !S.project) return;
    const w = S.project.world;
    const ext = (w.resolution - 1) * w.metres_per_pixel;
    const half = w.metres_per_pixel / 2;
    await showChangeOutline(URL.createObjectURL(await r.blob()), [-half, -half, ext + half, ext + half]);
  } catch {
    /* the outline is a convenience: never let it break an edit */
  }
}
