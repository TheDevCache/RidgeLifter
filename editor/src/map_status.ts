// The status bar, the hover probe and the layer-stack popup of the map (split out of map.ts).
import type { Coordinate } from "ol/coordinate";
import { call } from "./api";
import { debounce } from "./dom";
import { extentM } from "./store";

export const statusEl = () => document.getElementById("statusbar")!;
export let statusExtra = "";
export function setStatusExtra(s: string): void {
  statusExtra = s;
  renderStatus(lastCoord);
}
export let lastCoord: Coordinate | null = null;
export let hoverInfo = "";

export function renderStatus(c: Coordinate | null): void {
  const ext = extentM();
  const parts: string[] = [];
  if (c) parts.push(`x ${c[0].toFixed(0)} m, y ${c[1].toFixed(0)} m  (norm ${(c[0] / ext).toFixed(3)}, ${(1 - c[1] / ext).toFixed(3)})`);
  if (hoverInfo) parts.push(hoverInfo);
  if (statusExtra) parts.push(statusExtra);
  statusEl().textContent = parts.join("   |   ");
}

export const probeHover = debounce(async (c: Coordinate, alt: boolean, px: number[]) => {
  try {
    if (alt) {
      const s = await call<any>("sample", { at: "stack", args: { x: c[0], y: c[1], space: "m" } });
      showStack(s, px);
    } else {
      hideStack();
      const p = await call<any[]>("sample", { at: "points", args: { points: [[c[0], c[1]]], space: "m" } });
      hoverInfo = `height ${p[0].height_m.toFixed(1)} m, slope ${p[0].slope_deg.toFixed(0)}°`;
      renderStatus(lastCoord);
    }
  } catch {
    /* outside the map etc.: ignore */
  }
}, 120);

export function onPointerMove(evt: any): void {
  if (evt.dragging) return;
  lastCoord = evt.coordinate;
  renderStatus(lastCoord);
  probeHover(evt.coordinate, !!evt.originalEvent.altKey, evt.pixel);
}

export function showStack(s: any, px: number[]): void {
  const el = document.getElementById("stackpop")!;
  el.hidden = false;
  el.style.left = `${px[0] + 16}px`;
  el.style.top = `${px[1] + 16}px`;
  const rows = s.layers
    .slice()
    .reverse()
    .map((r: any) => `<tr class="${r.change_m ? "chg" : ""}"><td>${r.layer}</td><td>${r.rule}</td><td>${r.before_m.toFixed(1)} → ${r.after_m.toFixed(1)}</td><td>${r.change_m >= 0 ? "+" : ""}${r.change_m.toFixed(1)}</td></tr>`)
    .join("");
  el.innerHTML = `<b>height ${s.height_m.toFixed(1)} m</b> <span class="dim">winner: ${s.winner ?? "-"}</span><table>${rows}</table>`;
}
export function hideStack(): void {
  document.getElementById("stackpop")!.hidden = true;
}
window.addEventListener("keyup", (e) => {
  if (e.key === "Alt") hideStack();
});


