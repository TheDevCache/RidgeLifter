import { S } from "./store";

/** The "drawn: v410 / live: v412" indicator in the status bar. Amber when the map has lagged the document by more than 2 s. */
let lagSince = 0;

export function noteLiveVersion(v: unknown): void {
  if (typeof v === "number" && v > S.liveVersion) S.liveVersion = v;
}

export function initLagIndicator(): void {
  const bar = document.getElementById("statusbar");
  if (!bar || !bar.parentElement) return;
  const el = document.createElement("div");
  el.id = "lagind";
  bar.parentElement.appendChild(el);
  window.setInterval(() => {
    const live = Math.max(S.liveVersion, S.version);
    const now = performance.now();
    if (live > S.version) {
      if (!lagSince) lagSince = now;
    } else {
      lagSince = 0;
    }
    const late = lagSince > 0 && now - lagSince > 2000;
    el.textContent = `drawn: v${S.version} / live: v${live}`;
    el.className = late ? "amber" : "";
    el.title = late ? "the map is behind the document: it will catch up, or reload the page" : "the map is up to date";
  }, 250);
}
